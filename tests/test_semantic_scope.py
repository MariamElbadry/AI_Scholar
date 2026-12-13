import asyncio

import numpy as np

from backend.services import rag_service, semantic_scope
from query_router import RouteDecision, ScopeResult
from scripts import retrieval


class FakeModel:
    """Research texts point one way, everyday texts the other."""

    def encode(self, texts, normalize_embeddings=True):
        rows = []
        for text in texts:
            if text in semantic_scope.IN_SCOPE_ANCHORS or "بالطاقه" in text:
                rows.append([1.0, 0.0])
            elif text in semantic_scope.OUT_OF_SCOPE_ANCHORS or "كيكة" in text:
                rows.append([0.0, 1.0])
            else:
                rows.append([0.7071, 0.7071])
        return np.asarray(rows, dtype=np.float32)


def _use_fake(monkeypatch, on=True):
    monkeypatch.setattr(retrieval, "bge_model", lambda: FakeModel())
    monkeypatch.setattr(semantic_scope, "_anchors", {})
    if on:
        monkeypatch.setenv("AI_SCHOLAR_SEMANTIC_SCOPE", "true")
    else:
        monkeypatch.delenv("AI_SCHOLAR_SEMANTIC_SCOPE", raising=False)


def test_accepts_clear_questions_only(monkeypatch):
    _use_fake(monkeypatch)
    assert semantic_scope.clearly_in_scope("التنبؤ بالطاقه")
    assert not semantic_scope.clearly_in_scope("اعملي وصفة كيكة")
    assert not semantic_scope.clearly_in_scope("something unclear")


def test_disabled_by_default(monkeypatch):
    _use_fake(monkeypatch, on=False)
    assert not semantic_scope.clearly_in_scope("التنبؤ بالطاقه")


def test_errors_fall_back_to_the_qwen_gate(monkeypatch):
    monkeypatch.setenv("AI_SCHOLAR_SEMANTIC_SCOPE", "true")

    def broken():
        raise OSError("model missing")

    monkeypatch.setattr(retrieval, "bge_model", broken)
    assert not semantic_scope.clearly_in_scope("التنبؤ بالطاقه")


def _route(monkeypatch, question):
    asked = []

    async def gate(question, recent_messages=None):
        asked.append(question)
        return ScopeResult(in_scope=False, reason="Qwen gate", fixed_reply="out")

    captured = {}

    def route(question, scope_override=None, **kwargs):
        captured["scope"] = scope_override
        return RouteDecision(outcome="knowledge_base", reason="test", scope=scope_override)

    async def translate(question):
        return "Energy prediction"

    monkeypatch.setattr(rag_service, "translate_to_english", translate)
    monkeypatch.setattr(rag_service, "classify_scope_with_qwen", gate)
    monkeypatch.setattr(rag_service, "route_query", route)
    monkeypatch.setattr(rag_service, "get_rag_retriever", lambda: None)
    asyncio.run(rag_service.resolve_route(question))
    return captured["scope"], asked


def test_semantic_match_skips_the_qwen_gate(monkeypatch):
    _use_fake(monkeypatch)
    scope, asked = _route(monkeypatch, "التنبؤ بالطاقه")
    assert scope.in_scope and "BGE-M3" in scope.reason
    assert not asked


def test_unclear_questions_still_reach_the_qwen_gate(monkeypatch):
    _use_fake(monkeypatch)
    scope, asked = _route(monkeypatch, "something unclear")
    assert asked == ["something unclear"] and not scope.in_scope
