from sqlalchemy.orm import Session

from backend.database import SessionLocal
from backend.models import Conversation, Message
from backend.services.qwen_service import generate_response

RECENT_MESSAGES_LIMIT = 10
SUMMARY_THRESHOLD = 16
SUMMARY_BATCH_SIZE = 6

SUMMARY_PROMPT = """
You are a conversation memory manager.

Your task is to update a concise summary of an ongoing conversation.

Rules:
- Preserve important facts, decisions, requirements, and user preferences.
- Preserve technical details, names, numbers, and project context.
- Combine the previous summary with the new messages.
- Do not invent information.
- Remove repetition and irrelevant small talk.
- Write the summary in a clear, structured format.
- Keep the summary useful for answering future questions.
"""


async def summarize_old_messages(
    conversation: Conversation,
    pending_messages: list[Message],
) -> str:
    previous_summary = conversation.summary or "No previous summary."

    new_messages_text = "\n".join(
        f"{message.role}: {message.content}"
        for message in pending_messages
    )

    prompt = f"""
Previous conversation summary:

{previous_summary}

New messages to incorporate:

{new_messages_text}

Create an updated summary that preserves all important context.
"""

    return await generate_response(
        messages=[{"role": "user", "content": prompt}],
        system_prompt=SUMMARY_PROMPT,
        options={"temperature": 0.3, "num_ctx": 4096},
    )


def build_conversation_context(
    db: Session,
    conversation: Conversation,
) -> tuple[list[dict], bool]:
    """Build LLM context from stored summary and unsummarized messages.

    Returns (context_messages, needs_summary_update) without blocking on LLM summarization.
    """
    messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.asc(), Message.id.asc())
        .all()
    )

    total_messages = len(messages)
    if total_messages <= SUMMARY_THRESHOLD:
        return [
            {"role": message.role, "content": message.content}
            for message in messages
        ], False

    old_messages = messages[:-RECENT_MESSAGES_LIMIT]
    summarized_count = min(conversation.summary_message_count or 0, len(old_messages))
    pending_messages = old_messages[summarized_count:]
    needs_summary_update = len(pending_messages) >= SUMMARY_BATCH_SIZE

    context = []
    if conversation.summary:
        context.append({
            "role": "system",
            "content": f"Previous conversation memory:\n{conversation.summary}",
        })

    remaining_messages = messages[summarized_count:]
    context.extend(
        {"role": message.role, "content": message.content}
        for message in remaining_messages
    )

    return context, needs_summary_update


async def refresh_conversation_summary(conversation_id: str) -> None:
    """Background task to update conversation summary using an isolated DB session."""
    db = SessionLocal()
    try:
        conversation = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id)
            .first()
        )
        if conversation is None:
            return

        messages = (
            db.query(Message)
            .filter(Message.conversation_id == conversation.id)
            .order_by(Message.created_at.asc(), Message.id.asc())
            .all()
        )
        if len(messages) <= SUMMARY_THRESHOLD:
            return

        old_messages = messages[:-RECENT_MESSAGES_LIMIT]
        summarized_count = min(conversation.summary_message_count or 0, len(old_messages))
        pending_messages = old_messages[summarized_count:]

        if len(pending_messages) < SUMMARY_BATCH_SIZE:
            return

        updated_summary = await summarize_old_messages(conversation, pending_messages)
        conversation.summary = updated_summary
        conversation.summary_message_count = len(old_messages)
        db.commit()
    except Exception as error:
        db.rollback()
        print(f"[MEMORY BACKGROUND ERROR] {error}")
    finally:
        db.close()
