"""Accounts, private chat history and search. Ollama and the RAG router are stubbed."""

import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="ai_scholar_test_"))
_DB_FILE = _TMP / "test.db"
os.environ["AI_SCHOLAR_DATABASE_URL"] = f"sqlite:///{_DB_FILE.as_posix()}"
os.environ["AI_SCHOLAR_JWT_SECRET"] = "test-secret-for-unit-tests-only-0123456789"
os.environ["AI_SCHOLAR_ENABLE_WEB_SEARCH"] = "false"

# A database in the layout used before accounts existed, with one old chat.
with sqlite3.connect(_DB_FILE) as legacy:
    legacy.executescript(
        """
        CREATE TABLE conversations (
            id VARCHAR PRIMARY KEY, title VARCHAR NOT NULL, summary TEXT,
            summary_message_count INTEGER NOT NULL DEFAULT 0,
            created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL);
        CREATE TABLE messages (
            id VARCHAR PRIMARY KEY, conversation_id VARCHAR NOT NULL
                REFERENCES conversations(id) ON DELETE CASCADE,
            role VARCHAR NOT NULL, content TEXT NOT NULL, created_at DATETIME NOT NULL);
        INSERT INTO conversations VALUES
            ('legacy-chat', 'Old chat before accounts', NULL, 0,
             '2026-11-01 10:00:00', '2026-11-01 10:05:00');
        INSERT INTO messages VALUES
            ('legacy-msg', 'legacy-chat', 'user', 'An old question about BLEU scores',
             '2026-11-01 10:00:00');
        """
    )

from fastapi.testclient import TestClient  # noqa: E402

from backend import main  # noqa: E402
from backend.services import chat_service  # noqa: E402
from query_router import RetrievedChunk, RouteDecision, ScopeResult  # noqa: E402


async def _fake_route(question, recent_messages=None):
    return RouteDecision(
        outcome="knowledge_base",
        reason="test",
        scope=ScopeResult(in_scope=True, reason="test"),
        kb_chunks=[
            RetrievedChunk(
                chunk_id="c1", paper_id="openalex:W1",
                title="Sentiment Analysis of Egyptian Arabic Tweets",
                section_path="methods", page=3, text="We fine-tune MARBERT.",
                score=0.81,
            )
        ],
    )


async def _fake_stream(messages, system_prompt=None):
    question = messages[-1]["content"]
    for token in ["Answer to: ", question, " [1]"]:
        yield token


async def _fake_generate(messages, system_prompt=None, **kwargs):
    return "Stub title"


@pytest.fixture(scope="module")
def client():
    chat_service.resolve_route = _fake_route
    chat_service.generate_response_stream = _fake_stream
    chat_service.generate_response = _fake_generate
    with TestClient(main.app) as test_client:
        yield test_client


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _register(client, username, password="secret123"):
    response = client.post(
        "/api/auth/register", json={"username": username, "password": password}
    )
    assert response.status_code == 201, response.text
    return response.json()


def _ask(client, token, chat_id, question):
    response = client.post(
        f"/api/chats/{chat_id}/messages/stream",
        json={"content": question},
        headers=_auth(token),
    )
    assert response.status_code == 200, response.text
    events = [
        block.split("\n", 1)
        for block in response.text.strip().split("\n\n")
    ]
    return {name.removeprefix("event: "): json.loads(data.removeprefix("data: "))
            for name, data in events if name != "event: token"}


@pytest.fixture(scope="module")
def users(client):
    admin = _register(client, "Hana")
    other = _register(client, "mariam")
    return {"admin": admin, "other": other}


def test_first_account_is_admin_and_owns_old_chats(client, users):
    assert users["admin"]["user"]["is_admin"] is True
    assert users["admin"]["user"]["username"] == "hana"
    assert users["other"]["user"]["is_admin"] is False

    admin_chats = client.get("/api/chats", headers=_auth(users["admin"]["access_token"])).json()
    assert [chat["id"] for chat in admin_chats] == ["legacy-chat"]
    assert admin_chats[0]["updated_at"].endswith("Z")

    other_chats = client.get("/api/chats", headers=_auth(users["other"]["access_token"])).json()
    assert other_chats == []


def test_register_and_login_rules(client, users):
    taken = client.post("/api/auth/register", json={"username": "HANA", "password": "secret123"})
    assert taken.status_code == 409

    bad_name = client.post("/api/auth/register", json={"username": "a b", "password": "secret123"})
    assert bad_name.status_code == 422

    short = client.post("/api/auth/register", json={"username": "newuser", "password": "123"})
    assert short.status_code == 422

    wrong = client.post("/api/auth/login", json={"username": "hana", "password": "wrong-pass"})
    assert wrong.status_code == 401

    unknown = client.post("/api/auth/login", json={"username": "nobody", "password": "secret123"})
    assert unknown.status_code == 401

    ok = client.post("/api/auth/login", json={"username": " Hana ", "password": "secret123"})
    assert ok.status_code == 200
    me = client.get("/api/auth/me", headers=_auth(ok.json()["access_token"]))
    assert me.json()["username"] == "hana"


def test_requests_without_valid_token_are_rejected(client, users):
    assert client.get("/api/chats").status_code == 401
    assert client.get("/api/chats", headers=_auth("not-a-token")).status_code == 401

    import jwt
    from datetime import datetime, timedelta, timezone

    expired = jwt.encode(
        {"sub": users["admin"]["user"]["id"],
         "exp": datetime.now(timezone.utc) - timedelta(minutes=1)},
        os.environ["AI_SCHOLAR_JWT_SECRET"], algorithm="HS256",
    )
    response = client.get("/api/chats", headers=_auth(expired))
    assert response.status_code == 401
    assert "expired" in response.json()["detail"]


def test_chats_are_private_to_their_owner(client, users):
    admin, other = users["admin"]["access_token"], users["other"]["access_token"]
    chat = client.post("/api/chats", json={"title": "New Chat"}, headers=_auth(other)).json()

    for method, path, kwargs in [
        ("get", f"/api/chats/{chat['id']}", {}),
        ("patch", f"/api/chats/{chat['id']}", {"json": {"title": "hacked"}}),
        ("delete", f"/api/chats/{chat['id']}", {}),
        ("post", f"/api/chats/{chat['id']}/messages/stream", {"json": {"content": "hi"}}),
        ("get", "/api/chats/legacy-chat", {}),
    ]:
        token = admin if "legacy" not in path else other
        response = getattr(client, method)(path, headers=_auth(token), **kwargs)
        assert response.status_code == 404, (method, path, response.status_code)

    still_there = client.get(f"/api/chats/{chat['id']}", headers=_auth(other))
    assert still_there.status_code == 200
    assert still_there.json()["title"] == "New Chat"


def test_sources_are_saved_with_history(client, users):
    token = users["admin"]["access_token"]
    chat = client.post("/api/chats", json={"title": "New Chat"}, headers=_auth(token)).json()
    events = _ask(client, token, chat["id"], "What methods are used for Egyptian sentiment?")
    assert events["done"]["sources"][0]["title"].startswith("Sentiment Analysis")

    detail = client.get(f"/api/chats/{chat['id']}", headers=_auth(token)).json()
    user_msg, answer = detail["messages"]
    assert user_msg["role"] == "user" and user_msg["sources"] == []
    assert answer["role"] == "assistant"
    assert answer["route_outcome"] == "knowledge_base"
    assert answer["sources"][0]["page"] == 3
    assert answer["created_at"].endswith("Z")


def test_search_titles_and_messages(client, users):
    token = users["admin"]["access_token"]
    chat = client.post("/api/chats", json={"title": "New Chat"}, headers=_auth(token)).json()
    _ask(client, token, chat["id"], "ما هي طرق تحليل المشاعر للهجة المصرية؟")
    client.patch(f"/api/chats/{chat['id']}", json={"title": "Dialect sentiment notes"},
                 headers=_auth(token))

    def search(query, as_token=token):
        response = client.get("/api/chats/search", params={"q": query}, headers=_auth(as_token))
        assert response.status_code == 200, response.text
        return response.json()["results"]

    # Title search (case-insensitive)
    by_title = search("DIALECT sentiment")
    assert [r["id"] for r in by_title] == [chat["id"]]
    assert by_title[0]["title_match"] is True

    # Message search with Arabic normalization: "للهجه" (heh) finds "للهجة" (teh marbuta)
    by_text = search("للهجه المصريه")
    assert chat["id"] in [r["id"] for r in by_text]
    hit = next(r for r in by_text if r["id"] == chat["id"])
    assert hit["match_count"] >= 1 and "المصرية" in hit["matches"][0]["snippet"]

    # Old chat content is searchable too
    assert [r["id"] for r in search("bleu")] == ["legacy-chat"]

    # Another user never sees these results
    assert search("dialect", as_token=users["other"]["access_token"]) == []
    assert search("zzz-no-match") == []


def test_normalization_helper():
    norm = chat_service.normalize_search_text
    assert norm("إِنَّ الأَسَدَ") == norm("ان الاسد")
    assert norm("مستشفى") == norm("مستشفي")
    assert norm("NER") == "ner"
