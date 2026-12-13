import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend import auth, schemas
from backend.database import create_tables, get_db
from backend.models import User
from backend.services import chat_service
from backend.services.qwen_service import close_http_client

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


def warm_up():
    from backend.services import semantic_scope
    from scripts import retrieval

    try:
        if retrieval.CHUNKS.is_file():
            retrieval.search("warm up")
        if semantic_scope.enabled():
            semantic_scope.scope_margin("warm up")
        print("Search models ready", flush=True)
    except Exception as error:
        print(f"[WARM-UP WARNING] {error!r}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    if os.getenv("AI_SCHOLAR_WARM_UP", "").strip().lower() in {"1", "true", "yes"}:
        # Load the search models now so the first question does not wait for them.
        threading.Thread(target=warm_up, daemon=True).start()
    yield
    await close_http_client()


app = FastAPI(
    title="AI Scholar API",
    description="Local academic research assistant powered by Qwen",
    version="1.1.0",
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
# Auth Endpoints
# =========================


def _token_response(user: User) -> schemas.TokenResponse:
    return schemas.TokenResponse(
        access_token=auth.create_access_token(user),
        user=schemas.UserResponse.model_validate(user),
    )


@app.post("/api/auth/register", response_model=schemas.TokenResponse, status_code=201)
def register(data: schemas.AuthRequest, db: Session = Depends(get_db)):
    username = auth.normalize_username(data.username)
    error = auth.validate_credentials(username, data.password)
    if error:
        raise HTTPException(status_code=422, detail=error)
    if db.query(User).filter(User.username == username).first() is not None:
        raise HTTPException(status_code=409, detail="This username is already taken.")
    try:
        user = auth.register_user(db, username, data.password)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="This username is already taken.")
    return _token_response(user)


@app.post("/api/auth/login", response_model=schemas.TokenResponse)
def login(data: schemas.AuthRequest, db: Session = Depends(get_db)):
    user = auth.authenticate_user(
        db, auth.normalize_username(data.username), data.password
    )
    if user is None:
        raise HTTPException(status_code=401, detail="Wrong username or password.")
    return _token_response(user)


@app.get("/api/auth/me", response_model=schemas.UserResponse)
def me(current_user: User = Depends(auth.get_current_user)):
    return current_user


# =========================
# Conversation Endpoints
# =========================


@app.post("/api/chats", response_model=schemas.ConversationResponse)
def create_chat(
    chat: schemas.ConversationCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(auth.get_current_user),
):
    return chat_service.create_conversation(db, current_user.id, title=chat.title)


@app.get("/api/chats", response_model=list[schemas.ConversationResponse])
def list_chats(
    db: Session = Depends(get_db),
    current_user: User = Depends(auth.get_current_user),
):
    return chat_service.get_all_conversations(db, current_user.id)


@app.get("/api/chats/search", response_model=schemas.SearchResponse)
def search_chats(
    q: str = Query(min_length=1, max_length=200),
    limit: int = Query(30, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(auth.get_current_user),
):
    return {
        "query": q,
        "results": chat_service.search_conversations(
            db, current_user.id, q, limit=limit
        ),
    }


@app.get("/api/chats/{conversation_id}", response_model=schemas.ConversationDetail)
def get_chat(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(auth.get_current_user),
):
    conversation = chat_service.get_conversation(db, conversation_id, current_user.id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.patch("/api/chats/{conversation_id}", response_model=schemas.ConversationResponse)
def rename_chat(
    conversation_id: str,
    data: schemas.ConversationRename,
    db: Session = Depends(get_db),
    current_user: User = Depends(auth.get_current_user),
):
    conversation = chat_service.rename_conversation(
        db,
        conversation_id,
        data.title.strip(),
        current_user.id,
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.delete("/api/chats/{conversation_id}")
def delete_chat(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(auth.get_current_user),
):
    deleted = chat_service.delete_conversation(db, conversation_id, current_user.id)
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
    current_user: User = Depends(auth.get_current_user),
):
    result = await chat_service.send_message(
        db,
        conversation_id,
        data.content,
        current_user.id,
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
    current_user: User = Depends(auth.get_current_user),
):
    if chat_service.get_conversation(db, conversation_id, current_user.id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    user_id = current_user.id

    async def event_stream():
        async for event_name, payload in chat_service.send_message_stream(
            db,
            conversation_id,
            data.content,
            user_id,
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
