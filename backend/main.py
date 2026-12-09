import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend import schemas
from backend.database import create_tables, get_db
from backend.services import chat_service
from backend.services.qwen_service import close_http_client

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    yield
    await close_http_client()


app = FastAPI(
    title="AI Scholar API",
    description="Local academic research assistant powered by Qwen",
    version="1.0.0",
    lifespan=lifespan,
)


# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "AI Scholar API is running",
        "status": "success",
        "ui_url": "/ui/",
    }


# =========================
# Conversation Endpoints
# =========================


@app.post("/api/chats", response_model=schemas.ConversationResponse)
def create_chat(
    chat: schemas.ConversationCreate,
    db: Session = Depends(get_db),
):
    return chat_service.create_conversation(db, title=chat.title)


@app.get("/api/chats", response_model=list[schemas.ConversationResponse])
def list_chats(db: Session = Depends(get_db)):
    return chat_service.get_all_conversations(db)


@app.get("/api/chats/{conversation_id}", response_model=schemas.ConversationDetail)
def get_chat(
    conversation_id: str,
    db: Session = Depends(get_db),
):
    conversation = chat_service.get_conversation(db, conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.patch("/api/chats/{conversation_id}", response_model=schemas.ConversationResponse)
def rename_chat(
    conversation_id: str,
    data: schemas.ConversationRename,
    db: Session = Depends(get_db),
):
    conversation = chat_service.rename_conversation(
        db,
        conversation_id,
        data.title.strip(),
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.delete("/api/chats/{conversation_id}")
def delete_chat(
    conversation_id: str,
    db: Session = Depends(get_db),
):
    deleted = chat_service.delete_conversation(db, conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"message": "Conversation deleted successfully"}


# =========================
# Message Endpoints
# =========================


@app.post("/api/chats/{conversation_id}/messages")
async def send_chat_message(
    conversation_id: str,
    data: schemas.MessageCreate,
    db: Session = Depends(get_db),
):
    result = await chat_service.send_message(
        db,
        conversation_id,
        data.content,
    )

    if result is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    if result.get("error"):
        raise HTTPException(
            status_code=503,
            detail={
                "message": result["error"],
                "user_message": schemas.MessageResponse.model_validate(
                    result["user_message"]
                ).model_dump(mode="json"),
            },
        )

    return {
        "user_message": schemas.MessageResponse.model_validate(
            result["user_message"]
        ),
        "assistant_message": schemas.MessageResponse.model_validate(
            result["assistant_message"]
        ),
        "route_outcome": result.get("route_outcome"),
        "sources": result.get("sources", []),
    }


@app.post("/api/chats/{conversation_id}/messages/stream")
async def send_chat_message_stream(
    conversation_id: str,
    data: schemas.MessageCreate,
    db: Session = Depends(get_db),
):
    async def event_stream():
        async for event_name, payload in chat_service.send_message_stream(
            db,
            conversation_id,
            data.content,
        ):
            yield f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if UI_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(UI_DIR), html=True), name="ui")
