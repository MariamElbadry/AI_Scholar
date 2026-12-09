import asyncio
from datetime import datetime, timezone
from typing import AsyncGenerator

from sqlalchemy.orm import Session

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
from query_router import FIXED_OUT_OF_SCOPE_REPLY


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
        conversation = get_conversation(db, conversation_id)
        # Only overwrite if the user hasn't manually renamed it
        if conversation is not None and conversation.title == expected_fallback_title:
            conversation.title = title
            db.commit()
    except Exception as error:
        db.rollback()
        print(f"[TITLE BACKGROUND ERROR] {error}")
    finally:
        db.close()


def create_conversation(db: Session, title: str = "New Chat"):
    conversation = Conversation(title=title)
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def get_all_conversations(db: Session):
    return (
        db.query(Conversation)
        .order_by(Conversation.updated_at.desc())
        .all()
    )


def get_conversation(db: Session, conversation_id: str):
    return (
        db.query(Conversation)
        .filter(Conversation.id == conversation_id)
        .first()
    )


def rename_conversation(
    db: Session,
    conversation_id: str,
    new_title: str,
):
    conversation = get_conversation(db, conversation_id)
    if conversation is None:
        return None

    conversation.title = new_title
    conversation.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(conversation)
    return conversation


def delete_conversation(db: Session, conversation_id: str):
    conversation = get_conversation(db, conversation_id)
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
):
    conversation = get_conversation(db, conversation_id)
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

    if decision.outcome in ("out_of_scope", "insufficient_evidence"):
        answer = decision.reply_text or FIXED_OUT_OF_SCOPE_REPLY
    else:
        routed_system_prompt = build_routed_system_prompt(SYSTEM_PROMPT, decision)
        try:
            answer = await generate_response(
                messages,
                system_prompt=routed_system_prompt,
            )
        except Exception as error:
            print(f"[QWEN ERROR] {error!r}")
            return {
                "user_message": user_message,
                "assistant_message": None,
                "error": "The AI model is currently unavailable. Make sure Ollama is running with qwen3:4b.",
            }

    try:
        assistant_message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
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
        if decision.outcome != "out_of_scope":
            asyncio.create_task(
                _refine_title_background(conversation_id, content, fallback_title)
            )

    db.refresh(conversation)

    if needs_summary_update and decision.outcome != "out_of_scope":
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
) -> AsyncGenerator[tuple[str, dict], None]:
    """Save user message, stream assistant tokens, persist answer and title."""
    conversation = get_conversation(db, conversation_id)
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

    decision = await resolve_route(content, recent_messages=messages[:-1])
    sources = extract_sources_payload(decision)

    if decision.outcome in ("out_of_scope", "insufficient_evidence"):
        full_answer = decision.reply_text or FIXED_OUT_OF_SCOPE_REPLY
        yield ("token", {"content": full_answer})
    else:
        routed_system_prompt = build_routed_system_prompt(SYSTEM_PROMPT, decision)
        chunks: list[str] = []
        try:
            async for token in generate_response_stream(
                messages,
                system_prompt=routed_system_prompt,
            ):
                chunks.append(token)
                yield ("token", {"content": token})
        except Exception as error:
            print(f"[QWEN STREAM ERROR] {error!r}")
            yield (
                "error",
                {
                    "message": "The AI model is currently unavailable. Make sure Ollama is running with qwen3:4b.",
                    "status": 503,
                },
            )
            return

        full_answer = "".join(chunks).strip()
        if not full_answer:
            full_answer = "I could not generate a response. Please try again."

    try:
        assistant_message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=full_answer,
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
        if decision.outcome != "out_of_scope":
            asyncio.create_task(
                _refine_title_background(conversation_id, content, fallback_title)
            )

    db.refresh(conversation)

    if needs_summary_update and decision.outcome != "out_of_scope":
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
