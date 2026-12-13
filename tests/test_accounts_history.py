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


def test_account_papers_and_private_history(client, users, tmp_path, monkeypatch):
    from backend.services import rag_service
    from scripts import retrieval

    chunks = tmp_path / "papers.jsonl"
    chunks.write_text(json.dumps({
        "source_id": "openalex:W123", "chunk_id": "openalex:W123::c01",
        "title": "Dental detection", "page_start": 3, "page_end": 4,
        "source_url": "https://example.org/paper", "text": "Dental AI uses YOLO. The study evaluates detection of dental lesions in X-rays.",
    }) + "\n", encoding="utf8")
    monkeypatch.setattr(retrieval, "CHUNKS", chunks)
    monkeypatch.setattr(retrieval, "KB", tmp_path)
    monkeypatch.setattr(retrieval, "CACHE", tmp_path / "cache.db")
    monkeypatch.delenv("SCHOLAR_EMBED_MODEL", raising=False)
    monkeypatch.delenv("SCHOLAR_BGE_DB", raising=False)
    monkeypatch.delenv("AI_SCHOLAR_SEMANTIC_SCOPE", raising=False)
    monkeypatch.setattr(rag_service, "ENABLE_WEB_SEARCH", False)
    monkeypatch.setattr(rag_service, "_rag_initialized", False)
    monkeypatch.setattr(rag_service, "_rag_retriever", None)
    monkeypatch.setattr(rag_service, "RAG_INDEX_PATH", "")
    monkeypatch.setattr(rag_service, "RAG_CHUNKS_PATH", "")
    monkeypatch.setattr(chat_service, "resolve_route", rag_service.resolve_route)

    async def reply(messages, system_prompt):
        assert "Dental AI uses YOLO." in system_prompt
        yield "Dental detection [1]."

    monkeypatch.setattr(chat_service, "generate_response_stream", reply)
    ids = []
    for account in users.values():
        token = account["access_token"]
        chat = client.post("/api/chats", json={"title": "Research"}, headers=_auth(token)).json()
        ids.append(chat["id"])
        events = _ask(client, token, chat["id"], "AI dental detection")
        assert events["evidence"]["sources"] == events["done"]["sources"]
        source = events["done"]["sources"][0]
        assert source["page_end"] == 4 and source["source_url"].endswith("/paper")
        assert "openalex:" not in json.dumps(source)
        detail = client.get("/api/chats/" + chat["id"], headers=_auth(token)).json()
        assert detail["messages"][-1]["sources"] == [source]
        assert detail["messages"][-1]["content"] == "Dental detection [1]."

    path = "/api/chats/" + ids[0]
    assert client.get(path, headers=_auth(token)).status_code == 404
    assert client.post(path + "/messages/stream", json={"content": "AI"}).status_code == 401
    monkeypatch.setattr(retrieval, "CHUNKS", tmp_path / "missing.jsonl")

    async def general(messages, system_prompt):
        assert "general knowledge, not the AI Scholar paper collection" in system_prompt
        yield "General answer."

    monkeypatch.setattr(chat_service, "generate_response_stream", general)
    missing = _ask(client, token, ids[1], "AI dental detection")["done"]
    assert missing["route_outcome"] == "llm_direct"
    assert not missing["sources"]
    assert "verify" in chat_service.grounded_answer("Unsupported [5]", [source])
    assert "verify" in chat_service.grounded_answer("No reference", [source])


def test_configured_retriever_and_citation_guard(client, users, monkeypatch):
    from backend.services import rag_service

    class Custom:
        is_ready = True

        def retrieve(self, query, top_k):
            return [RetrievedChunk("c2", "p2", "Configured study", "Results", 6, "Evidence", 0.91)]

    monkeypatch.setattr(rag_service, "_rag_initialized", True)
    monkeypatch.setattr(rag_service, "_rag_retriever", Custom())
    monkeypatch.setattr(chat_service, "resolve_route", rag_service.resolve_route)
    token = users["other"]["access_token"]
    chat = client.post("/api/chats", json={"title": "Custom"}, headers=_auth(token)).json()
    response = client.post("/api/chats/" + chat["id"] + "/messages",
                           json={"content": "AI detection"}, headers=_auth(token))
    assert response.status_code == 200
    assert response.json()["sources"][0]["title"] == "Configured study"
    # The mock returns an uncited title, which must never become the saved answer.
    assert "verify" in response.json()["assistant_message"]["content"]


@pytest.mark.parametrize("suffix", ["/messages", "/messages/stream"])
def test_blank_messages_are_rejected(client, users, suffix):
    headers = _auth(users["other"]["access_token"])
    chat = client.post("/api/chats", json={"title": "Blank"}, headers=headers).json()
    path = f"/api/chats/{chat['id']}"
    assert client.post(path + suffix, json={"content": " \n\t "}, headers=headers).status_code == 422
    assert client.get(path, headers=headers).json()["messages"] == []


def test_model_failure_is_not_a_refusal(client, users, monkeypatch):
    from backend.services import rag_service

    async def unavailable(**kwargs):
        raise ConnectionError("No model")

    monkeypatch.setattr(rag_service, "generate_response", unavailable)
    monkeypatch.setattr(chat_service, "resolve_route", rag_service.resolve_route)
    token = users["other"]["access_token"]
    chat = client.post("/api/chats", json={"title": "Scope"}, headers=_auth(token)).json()
    result = _ask(client, token, chat["id"], "Could you explain that?")["done"]
    assert result["route_outcome"] == "model_unavailable"
    assert "Ollama" in result["assistant_message"]["content"]
    result = _ask(client, token, chat["id"], "كيف أعمل وصفة كيك؟")["done"]
    assert result["route_outcome"] == "out_of_scope"
    assert "خارج نطاق" in result["assistant_message"]["content"]


def test_citation_guard_keeps_partially_cited_answer():
    answer = chat_service.grounded_answer("Supported [1]. Verify independently [9].", [{"index": 1}])
    assert "Supported [1]. Verify independently." in answer
    assert "[9]" not in answer and "verify those claims" in answer


def test_local_relevance_and_minimum_length(tmp_path, monkeypatch):
    from scripts import retrieval

    def record(i, title, text):
        return dict(chunk_id=str(i), source_id=str(i), title=title, text=text)

    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text("\n".join(map(json.dumps, [
        record(1, "Model dental detection", "Just a short heading"),
        record(2, "Dental detection", "Dental detection uses images from clinical datasets to identify lesions."),
        record(3, "Model evaluation", "The study evaluates classification of handwritten digits with a model."),
    ])), encoding="utf8")
    monkeypatch.setattr(retrieval, "CHUNKS", chunks)
    monkeypatch.setattr(retrieval, "KB", tmp_path)
    monkeypatch.setattr(retrieval, "CACHE", tmp_path / "fts.db")
    monkeypatch.delenv("SCHOLAR_EMBED_MODEL", raising=False)
    monkeypatch.delenv("AI_SCHOLAR_LOCAL_MIN_RELEVANCE", raising=False)
    papers, _ = retrieval.search("model dental detection")
    assert [p["chunk_id"] for p in papers] == ["2"]
    assert retrieval.search("model lattice gauge renormalization QCD")[0] == []
