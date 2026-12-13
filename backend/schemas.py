import json
from datetime import datetime, timezone
from typing import Any, Optional, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _as_utc(value):
    # SQLite returns naive datetimes; they are stored in UTC.
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


# =========================
# Auth Schemas
# =========================

class AuthRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class UserResponse(BaseModel):
    id: str
    username: str
    is_admin: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @field_validator("created_at", mode="before")
    @classmethod
    def utc_dates(cls, value):
        return _as_utc(value)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserResponse


# =========================
# Message Schemas
# =========================

class MessageCreate(BaseModel):
    content: str = Field(min_length=1, max_length=4000)

    @field_validator("content", mode="before")
    @classmethod
    def strip_content(cls, value):
        return value.strip() if isinstance(value, str) else value


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    sources: list[dict[str, Any]] = []
    route_outcome: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @field_validator("created_at", mode="before")
    @classmethod
    def utc_dates(cls, value):
        return _as_utc(value)

    @field_validator("sources", mode="before")
    @classmethod
    def parse_sources(cls, value):
        if value is None or value == "":
            return []
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                return []
            return parsed if isinstance(parsed, list) else []
        return value


# =========================
# Conversation Schemas
# =========================

class ConversationCreate(BaseModel):
    title: str = "New Chat"


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=150)


class ConversationResponse(BaseModel):
    id: str
    title: str
    summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def utc_dates(cls, value):
        return _as_utc(value)


class ConversationDetail(ConversationResponse):
    messages: list[MessageResponse] = []


# =========================
# Search Schemas
# =========================

class MessageMatch(BaseModel):
    message_id: str
    role: Literal["user", "assistant"]
    snippet: str
    created_at: datetime

    @field_validator("created_at", mode="before")
    @classmethod
    def utc_dates(cls, value):
        return _as_utc(value)


class ConversationSearchResult(BaseModel):
    id: str
    title: str
    updated_at: datetime
    title_match: bool
    match_count: int
    matches: list[MessageMatch] = []

    @field_validator("updated_at", mode="before")
    @classmethod
    def utc_dates(cls, value):
        return _as_utc(value)


class SearchResponse(BaseModel):
    query: str
    results: list[ConversationSearchResult] = []
