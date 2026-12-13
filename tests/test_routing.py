import asyncio

import pytest

import query_router
from backend.services import rag_service
from query_router import RetrievedChunk, ScopeResult, WebSearchResult


class Papers(rag_service.LocalPapers):
    def __init__(self, score):
        self.score, self.queries = score, []

    @property
    def is_ready(self):
        return True

    def retrieve(self, query, top_k=5):
        self.queries.append(query)
        return [RetrievedChunk(chunk_id="c1", paper_id="p1", title="Paper", section_path="abstract",
                               page=1, text="Evidence.", score=self.score)]


@pytest.fixture
def route(monkeypatch):
    def run(question, score=0.9, web=(), in_scope=True):
        papers, searched, translated = Papers(score), [], []

        async def gate(question, recent_messages=None):
            return ScopeResult(in_scope=in_scope, reason="gate", fixed_reply="Out of scope.")

        async def translate(question):
            translated.append(question)
            return "Energy prediction"

        def web_search(query, max_results=4):
            searched.append(query)
            return list(web)

        monkeypatch.setenv("SCHOLAR_BGE_DB", "embeddings.sqlite3")
        monkeypatch.setattr(rag_service, "check_scope", lambda q: ScopeResult(
            in_scope=False, reason="unclear", is_ambiguous=True))
        monkeypatch.setattr(rag_service.semantic_scope, "clearly_in_scope", lambda q: False)
        monkeypatch.setattr(rag_service, "classify_scope_with_qwen", gate)
        monkeypatch.setattr(rag_service, "translate_to_english", translate)
        monkeypatch.setattr(rag_service, "get_rag_retriever", lambda: papers)
        monkeypatch.setattr(rag_service, "ENABLE_WEB_SEARCH", True)
        monkeypatch.setattr(query_router, "free_web_search", web_search)
        decision = asyncio.run(rag_service.resolve_route(question))
        return decision, papers.queries, searched, translated
    return run


WEB = [WebSearchResult(title="Site", url="https://example.org", snippet="Energy AI.")]


def test_non_ai_questions_are_not_searched(route):
    decision, papers, web, translated = route("التنبؤ بالطاقه", in_scope=False, web=WEB)
    assert decision.outcome == "out_of_scope"
    assert not papers and not web and not translated


def test_matching_papers_answer_first(route):
    decision, papers, web, translated = route("التنبؤ بالطاقه", score=0.7, web=WEB)
    assert decision.outcome == "knowledge_base"
    assert papers == ["Energy prediction"] and translated == ["التنبؤ بالطاقه"]
    assert not web


def test_weak_papers_fall_back_to_web(route):
    decision, _, web, _ = route("predict energy", score=0.5, web=WEB)
    assert decision.outcome == "web_search" and web == ["predict energy"]


def test_ai_question_without_any_evidence_gets_general_answer(route):
    decision, _, _, translated = route("predict energy", score=0.5)
    assert decision.outcome == "llm_direct" and not decision.kb_chunks
    assert not translated
    prompt = rag_service.build_routed_system_prompt("Base.", decision)
    assert "general knowledge, not the AI Scholar paper collection" in prompt
