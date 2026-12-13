import asyncio
import json
import re
import unicodedata
from datetime import datetime, timezone
from typing import AsyncGenerator, Optional

from sqlalchemy.orm import Session

from answer_guard import guard_answer
from query_router import insufficient_evidence_reply, model_unavailable_reply

from backend import schemas
from backend.database import SessionLocal
from backend.models import Conversation, Message
from backend.services.memory_service import (
    build_conversation_context,
    refresh_conversation_summary,
)
from backend.services.qwen_service import (
    SYSTEM_PROMPT,
    generate_response,
    generate_response_stream,
)
from backend.services.rag_service import (
    build_routed_system_prompt,
    extract_sources_payload,
    resolve_route,
)


def answer_context(messages):
    # Keep the evidence prompt in the context window even for long conversations.
    history = [
        {"role": "user" if m["role"] == "system" else m["role"], "content": m["content"][:500]}
        for m in messages[:-1][-4:]
    ]
    return [*history, messages[-1]]


# Outcomes where the model wrote an answer, so titles and summaries are worth refreshing.
ANSWERED_OUTCOMES = {"knowledge_base", "web_search", "llm_direct"}


def needs_model_answer(decision, sources):
    """Papers and web results need sources; a general AI answer needs none."""
    if decision.outcome == "llm_direct":
        return True
    return decision.outcome in {"knowledge_base", "web_search"} and bool(sources)


def checked_answer(answer, sources):
    return grounded_answer(answer, sources) if sources else answer


def grounded_answer(answer, sources):
    return guard_answer(answer, (item["index"] for item in sources))


async def generate_conversation_title(first_message: str) -> str:
    prompt = f"""
Generate a short title for this conversation.

Rules:
- Maximum 6 words.
- Reflect the main topic of the user's message.
- Use the same language as the user's message.
- Return only the title.
- Do not explain your answer.
- Do not include reasoning or thinking.
- Do not use Markdown or quotation marks.

User message:
{first_message}
"""

    title = await generate_response(
        messages=[{"role": "user", "content": prompt}],
        options={"num_predict": 400, "temperature": 0.3},
    )

    # For Qwen3, only accept the generated title if thinking completed cleanly
    if "</think>" in title:
        title = title.split("</think>")[-1].strip()
    elif title.lstrip().startswith(("Okay,", "Let me", "First,", "The user", "Hmm", "I need")):
        return ""

    title = title.strip().strip('"').strip("'").splitlines()[0].strip()
    if len(title) > 80:
        return ""
    return title


def build_fallback_title(first_message: str) -> str:
    words = first_message.strip().split()
    if not words:
        return "New Chat"
    title = " ".join(words[:6])
    if len(words) > 6:
        title += "…"
    return title[:150]


async def _refine_title_background(
    conversation_id: str,
    first_message: str,
    expected_fallback_title: str,
) -> None:
    db = SessionLocal()
    try:
        title = await generate_conversation_title(first_message)
        if not title:
            return
        conversation = db.get(Conversation, conversation_id)
        # Only overwrite if the user hasn't manually renamed it
        if conversation is not None and conversation.title == expected_fallback_title:
            conversation.title = title
            db.commit()
    except Exception as error:
        db.rollback()
        print(f"[TITLE BACKGROUND ERROR] {error}")
    finally:
        db.close()


def create_conversation(db: Session, user_id: str, title: str = "New Chat"):
    conversation = Conversation(title=title, user_id=user_id)
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def get_all_conversations(db: Session, user_id: str):
    return (
        db.query(Conversation)
        .filter(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc())
        .all()
    )


def get_conversation(db: Session, conversation_id: str, user_id: str):
    return (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
        .first()
    )


def rename_conversation(
    db: Session,
    conversation_id: str,
    new_title: str,
    user_id: str,
):
    conversation = get_conversation(db, conversation_id, user_id)
    if conversation is None:
        return None

    conversation.title = new_title
    conversation.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(conversation)
    return conversation


def delete_conversation(db: Session, conversation_id: str, user_id: str):
    conversation = get_conversation(db, conversation_id, user_id)
    if conversation is None:
        return False

    db.delete(conversation)
    db.commit()
    return True


def _get_fallback_history(db: Session, conversation_id: str) -> list[dict]:
    history = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc(), Message.id.asc())
        .all()
    )
    return [
        {"role": message.role, "content": message.content}
        for message in history
    ]


def _should_generate_title(db: Session, conversation: Conversation) -> bool:
    if conversation.title != "New Chat":
        return False
    user_messages_count = (
        db.query(Message)
        .filter(
            Message.conversation_id == conversation.id,
            Message.role == "user",
        )
        .count()
    )
    return user_messages_count == 1


async def send_message(
    db: Session,
    conversation_id: str,
    content: str,
    user_id: str,
):
    conversation = get_conversation(db, conversation_id, user_id)
    if conversation is None:
        return None

    user_message = Message(
        conversation_id=conversation_id,
        role="user",
        content=content,
    )

    try:
        db.add(user_message)
        conversation.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(user_message)
    except Exception:
        db.rollback()
        raise

    needs_summary_update = False
    try:
        messages, needs_summary_update = build_conversation_context(db, conversation)
    except Exception as error:
        db.rollback()
        print(f"[MEMORY ERROR] {error}")
        messages = _get_fallback_history(db, conversation_id)

    decision = await resolve_route(content, recent_messages=messages[:-1])
    sources = extract_sources_payload(decision)

    if not needs_model_answer(decision, sources):
        answer = decision.reply_text or insufficient_evidence_reply(content)
    else:
        routed_system_prompt = build_routed_system_prompt(SYSTEM_PROMPT, decision)
        try:
            answer = await generate_response(
                answer_context(messages),
                system_prompt=routed_system_prompt,
            )
            answer = checked_answer(answer, sources)
        except Exception as error:
            print(f"[QWEN ERROR] {error!r}")
            return {
                "user_message": user_message,
                "assistant_message": None,
                "error": model_unavailable_reply(content),
            }

    try:
        assistant_message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            sources=json.dumps(sources, ensure_ascii=False) if sources else None,
            route_outcome=decision.outcome,
        )
        db.add(assistant_message)
        conversation.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(assistant_message)
    except Exception:
        db.rollback()
        raise

    if _should_generate_title(db, conversation):
        fallback_title = build_fallback_title(content)
        conversation.title = fallback_title
        db.commit()
        if decision.outcome in ANSWERED_OUTCOMES:
            asyncio.create_task(
                _refine_title_background(conversation_id, content, fallback_title)
            )

    db.refresh(conversation)

    if needs_summary_update and decision.outcome in ANSWERED_OUTCOMES:
        asyncio.create_task(refresh_conversation_summary(conversation_id))

    return {
        "user_message": user_message,
        "assistant_message": assistant_message,
        "route_outcome": decision.outcome,
        "sources": sources,
        "error": None,
    }


async def send_message_stream(
    db: Session,
    conversation_id: str,
    content: str,
    user_id: str,
) -> AsyncGenerator[tuple[str, dict], None]:
    """Save user message, stream assistant tokens, persist answer and title."""
    conversation = get_conversation(db, conversation_id, user_id)
    if conversation is None:
        yield ("error", {"message": "Conversation not found", "status": 404})
        return

    user_message = Message(
        conversation_id=conversation_id,
        role="user",
        content=content,
    )

    try:
        db.add(user_message)
        conversation.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(user_message)
    except Exception:
        db.rollback()
        raise

    yield (
        "user_message",
        schemas.MessageResponse.model_validate(user_message).model_dump(mode="json"),
    )

    needs_summary_update = False
    try:
        messages, needs_summary_update = build_conversation_context(db, conversation)
    except Exception as error:
        db.rollback()
        print(f"[MEMORY ERROR] {error}")
        messages = _get_fallback_history(db, conversation_id)

    yield ("status", {"text": "Looking through papers…"})
    decision = await resolve_route(content, recent_messages=messages[:-1])
    sources = extract_sources_payload(decision)
    # Send only the same routed evidence as the authenticated final event.
    if sources:
        yield ("evidence", {"sources": sources})

    if not needs_model_answer(decision, sources):
        full_answer = decision.reply_text or insufficient_evidence_reply(content)
        yield ("token", {"content": full_answer})
    else:
        routed_system_prompt = build_routed_system_prompt(SYSTEM_PROMPT, decision)
        chunks: list[str] = []
        try:
            async for token in generate_response_stream(
                answer_context(messages),
                system_prompt=routed_system_prompt,
            ):
                chunks.append(token)
                yield ("token", {"content": token})
        except Exception as error:
            print(f"[QWEN STREAM ERROR] {error!r}")
            yield (
                "error",
                {
                    "message": model_unavailable_reply(content),
                    "status": 503,
                },
            )
            return

        full_answer = checked_answer("".join(chunks).strip(), sources)

    try:
        assistant_message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=full_answer,
            sources=json.dumps(sources, ensure_ascii=False) if sources else None,
            route_outcome=decision.outcome,
        )
        db.add(assistant_message)
        conversation.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(assistant_message)
    except Exception:
        db.rollback()
        raise

    if _should_generate_title(db, conversation):
        fallback_title = build_fallback_title(content)
        conversation.title = fallback_title
        db.commit()
        if decision.outcome in ANSWERED_OUTCOMES:
            asyncio.create_task(
                _refine_title_background(conversation_id, content, fallback_title)
            )

    db.refresh(conversation)

    if needs_summary_update and decision.outcome in ANSWERED_OUTCOMES:
        asyncio.create_task(refresh_conversation_summary(conversation_id))

    yield (
        "done",
        {
            "assistant_message": schemas.MessageResponse.model_validate(
                assistant_message
            ).model_dump(mode="json"),
            "conversation": schemas.ConversationResponse.model_validate(
                conversation
            ).model_dump(mode="json"),
            "route_outcome": decision.outcome,
            "sources": sources,
        },
    )


# =========================
# Search
# =========================

_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ARABIC_LETTER_MAP = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ة": "ه",
    "ى": "ي",
})


def normalize_search_text(text: str) -> str:
    # e.g. "اللهجه" should match "اللهجة"
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _ARABIC_DIACRITICS.sub("", text)
    return text.translate(_ARABIC_LETTER_MAP)


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    # Keep the original index of every normalized character
    chars: list[str] = []
    index_map: list[int] = []
    for idx, char in enumerate(text):
        norm = normalize_search_text(char)
        for out in norm:
            chars.append(out)
            index_map.append(idx)
    return "".join(chars), index_map


def _make_snippet(text: str, query_norm: str, radius: int = 70) -> Optional[str]:
    norm, index_map = _normalize_with_map(text)
    pos = norm.find(query_norm)
    if pos < 0:
        return None
    start = index_map[pos]
    end = index_map[pos + len(query_norm) - 1] + 1
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    snippet = " ".join(text[left:right].split())
    snippet = re.sub(r"\*\*|__|`|(^|\s)#{1,6}\s", lambda m: m.group(1) or "", snippet)
    return ("…" if left > 0 else "") + snippet + ("…" if right < len(text) else "")


def search_conversations(
    db: Session,
    user_id: str,
    query: str,
    limit: int = 30,
    matches_per_chat: int = 3,
) -> list[dict]:
    query_norm = normalize_search_text(" ".join(query.split()))
    if not query_norm:
        return []

    conversations = get_all_conversations(db, user_id)
    if not conversations:
        return []
    by_id = {conversation.id: conversation for conversation in conversations}

    messages = (
        db.query(Message)
        .filter(Message.conversation_id.in_(list(by_id)))
        .order_by(Message.created_at.desc(), Message.id.desc())
        .all()
    )

    found: dict[str, list[dict]] = {}
    counts: dict[str, int] = {}
    for message in messages:
        if query_norm not in normalize_search_text(message.content):
            continue
        counts[message.conversation_id] = counts.get(message.conversation_id, 0) + 1
        bucket = found.setdefault(message.conversation_id, [])
        if len(bucket) < matches_per_chat:
            bucket.append({
                "message_id": message.id,
                "role": message.role,
                "snippet": _make_snippet(message.content, query_norm) or "",
                "created_at": message.created_at,
            })

    results = []
    for conversation in conversations:
        title_match = query_norm in normalize_search_text(conversation.title)
        if not title_match and conversation.id not in found:
            continue
        results.append({
            "id": conversation.id,
            "title": conversation.title,
            "updated_at": conversation.updated_at,
            "title_match": title_match,
            "match_count": counts.get(conversation.id, 0),
            "matches": found.get(conversation.id, []),
        })
        if len(results) >= limit:
            break
    return results
