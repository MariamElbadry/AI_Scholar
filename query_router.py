# -*- coding: utf-8 -*-
"""Query router for AI Scholar.

Handles:
1. Scope checking (AI research & applied AI domains vs. out-of-scope topics).
2. Knowledge-base retrieval via a pluggable retriever (e.g. FAISS HNSW RAG).
3. Free web search fallback via DuckDuckGo (`ddgs`) when available.
4. Graceful fallback to direct LLM mode when the RAG index is not connected yet.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

# Optional heavy/external dependencies — imported lazily/safely so the backend
# can run even before FAISS, SentenceTransformers, or ddgs are installed.
try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except ImportError:  # pragma: no cover
    SentenceTransformer = None

try:
    from ddgs import DDGS  # type: ignore
except ImportError:  # pragma: no cover
    DDGS = None


# Fixed reply required when a question is outside the AI research literature scope
FIXED_OUT_OF_SCOPE_REPLY = (
    "This question is outside the scope of the AI Scholar research collection "
    "(2025-2026 artificial intelligence literature and its covered applied domains). "
    "I do not hold information to answer it."
)

# The collection is read in English and Arabic, so fixed replies follow the question.
FIXED_OUT_OF_SCOPE_REPLY_AR = (
    "هذا السؤال خارج نطاق مجموعة أوراق AI Scholar البحثية "
    "(أدبيات الذكاء الاصطناعي 2025-2026 والمجالات التطبيقية التي تغطيها). "
    "لا أملك معلومات للإجابة عنه."
)

INSUFFICIENT_EVIDENCE_REPLY = (
    "I do not have enough verified evidence from the knowledge base or search "
    "to give a reliable answer to this question."
)
INSUFFICIENT_EVIDENCE_REPLY_AR = (
    "لا توجد أدلة موثوقة كافية في الأوراق أو في نتائج البحث "
    "للإجابة عن هذا السؤال بثقة."
)

MODEL_UNAVAILABLE_REPLY = (
    "The local Qwen model is not responding, so I cannot answer this yet. "
    "Start Ollama (or check AI_SCHOLAR_MODEL) and ask again."
)
MODEL_UNAVAILABLE_REPLY_AR = (
    "نموذج Qwen المحلي لا يستجيب الآن، لذلك لا أستطيع الإجابة. "
    "شغّل Ollama أو راجع AI_SCHOLAR_MODEL ثم اسأل مرة أخرى."
)

RETRIEVAL_FAILED_REPLY = "I couldn’t search the papers. Please try again later."
RETRIEVAL_FAILED_REPLY_AR = "تعذّر البحث في الأوراق. حاول مرة أخرى بعد قليل."

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_WORD_CHAR_RE = re.compile(r"[^\W\d_]")


def reply_language(question: str) -> str:
    """Return ``ar`` when most of the question is written in Arabic."""
    arabic = len(_ARABIC_CHAR_RE.findall(question or ""))
    words = len(_WORD_CHAR_RE.findall(question or ""))
    return "ar" if arabic and arabic * 2 >= words else "en"


def out_of_scope_reply(question: str) -> str:
    return FIXED_OUT_OF_SCOPE_REPLY_AR if reply_language(question) == "ar" else FIXED_OUT_OF_SCOPE_REPLY


def insufficient_evidence_reply(question: str) -> str:
    return INSUFFICIENT_EVIDENCE_REPLY_AR if reply_language(question) == "ar" else INSUFFICIENT_EVIDENCE_REPLY


def model_unavailable_reply(question: str) -> str:
    return MODEL_UNAVAILABLE_REPLY_AR if reply_language(question) == "ar" else MODEL_UNAVAILABLE_REPLY


def retrieval_failed_reply(question: str) -> str:
    return RETRIEVAL_FAILED_REPLY_AR if reply_language(question) == "ar" else RETRIEVAL_FAILED_REPLY

# Core + expanded keywords representing in-scope AI & applied research topics
IN_SCOPE_KEYWORDS = [
    "ai", "artificial intelligence", "machine learning", "ml", "deep learning", "dl",
    "nlp", "natural language processing", "computer vision", "cv", "generative",
    "llm", "large language model", "llms", "rag", "retrieval", "retrieval-augmented",
    "embedding", "embeddings", "transformer", "transformers", "diffusion", "robotics",
    "speech", "audio", "multimodal", "explainable", "xai", "trustworthy",
    "benchmark", "benchmarks", "dataset", "datasets", "training", "fine-tuning",
    "finetuning", "inference", "neural network", "neural networks", "paper", "papers",
    "research", "study", "studies", "literature", "healthcare", "education",
    "finance", "agriculture", "energy", "intrusion", "knowledge tracing",
]

EXPANDED_IN_SCOPE_KEYWORDS = sorted(
    set(IN_SCOPE_KEYWORDS)
    | {
        "hallucination", "hallucinations", "vision-language", "vision language",
        "vlm", "vlms", "visual tokens", "token", "tokens", "tokenization",
        "attention", "self-attention", "prompt", "prompting", "quantization",
        "vllm", "kernel", "kernels", "evaluation", "metric", "metrics",
        "model", "models", "method", "methods", "methodology", "architecture",
        "accuracy", "latency", "backpropagation", "gradient", "overfitting",
        "underfitting", "reinforcement learning", "rlhf", "lora", "qlora", "peft",
        "distillation", "pruning", "agent", "agents", "agentic", "chunking",
        "reranking", "faiss", "hnsw", "vector database", "cnn", "rnn", "lstm",
        "gan", "bert", "gpt", "qwen", "llama", "claude", "gemini", "ollama",
        "pytorch", "tensorflow", "scikit-learn", "object detection", "segmentation",
        "ocr", "asr", "tts", "classification", "regression", "clustering",
        "supervised", "unsupervised", "self-supervised", "few-shot", "zero-shot",
        "research gap", "research gaps", "citation", "citations", "evidence",
        # Common Arabic AI / research terms
        "ذكاء اصطناعي", "الذكاء الاصطناعي", "تعلم الآلة", "التعلم العميق",
        "معالجة اللغات", "شبكة عصبية", "الشبكات العصبية", "نموذج لغوي",
        "بحث علمي", "أوراق بحثية", "ورقة بحثية", "الاسترجاع المعزز",
    }
)

# Clear non-AI / everyday topics that are out of scope unless tied to AI research
CLEAR_OUT_OF_SCOPE_KEYWORDS = [
    "recipe", "cook", "cooking", "pasta", "cake", "bake", "baking",
    "weather", "forecast rain", "temperature today",
    "football", "soccer", "world cup", "basketball", "tennis",
    "movie", "movies", "song", "songs", "music lyrics", "horoscope",
    "flight ticket", "hotel booking", "stock price today", "bitcoin price today",
    "طبخ", "وصفة", "كيك", "طقس", "الطقس", "كرة القدم", "مباراة", "فيلم", "أغنية",
]

_IN_SCOPE_PATTERNS = [
    re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
    for kw in EXPANDED_IN_SCOPE_KEYWORDS
]
_OUT_OF_SCOPE_PATTERNS = [
    re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
    for kw in CLEAR_OUT_OF_SCOPE_KEYWORDS
]


@dataclass
class ScopeResult:
    in_scope: bool
    reason: str
    fixed_reply: Optional[str] = None
    is_ambiguous: bool = False


@dataclass
class RetrievedChunk:
    chunk_id: str
    paper_id: str
    title: str
    section_path: str
    page: Optional[int]
    text: str
    score: float


@dataclass
class WebSearchResult:
    title: str
    url: str
    snippet: str


RouteOutcome = Literal[
    "out_of_scope",
    "knowledge_base",
    "web_search",
    "insufficient_evidence",
    "llm_direct",
    "model_unavailable",
]


@dataclass
class RouteDecision:
    outcome: RouteOutcome
    reason: str
    scope: ScopeResult
    kb_chunks: List[RetrievedChunk] = field(default_factory=list)
    web_results: List[WebSearchResult] = field(default_factory=list)
    top_kb_score: Optional[float] = None
    reply_text: Optional[str] = None


@runtime_checkable
class BaseRetriever(Protocol):
    """Protocol that any RAG retriever (FAISS, custom pipeline, etc.) can implement."""

    @property
    def is_ready(self) -> bool: ...

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]: ...


def check_scope(question: str) -> ScopeResult:
    """Determine whether a user question is within the AI Scholar research scope.

    Uses word-boundary rule checks first. Ambiguous questions (no clear AI or
    non-AI signal) are marked ``is_ambiguous=True`` and default to
    ``in_scope=False`` unless an LLM scope gate overrides them.
    """
    if not question or not question.strip():
        return ScopeResult(
            in_scope=False,
            reason="Empty question",
            fixed_reply=out_of_scope_reply(question),
            is_ambiguous=False,
        )

    normalized = " ".join(question.lower().strip().split())

    has_ai_signal = any(pat.search(normalized) for pat in _IN_SCOPE_PATTERNS)
    if has_ai_signal:
        return ScopeResult(
            in_scope=True,
            reason="Matched AI / applied research scope keywords",
            fixed_reply=None,
            is_ambiguous=False,
        )

    has_non_ai_signal = any(pat.search(normalized) for pat in _OUT_OF_SCOPE_PATTERNS)
    if has_non_ai_signal:
        return ScopeResult(
            in_scope=False,
            reason="Matched non-AI everyday topic",
            fixed_reply=out_of_scope_reply(question),
            is_ambiguous=False,
        )

    return ScopeResult(
        in_scope=False,
        reason="No AI research scope signal found",
        fixed_reply=out_of_scope_reply(question),
        is_ambiguous=True,
    )


# Backwards-compatible alias
check_scope_v2 = check_scope


class KnowledgeBaseRetriever:
    """Wrapper around a FAISS HNSW index + chunk lookup records.

    Safely handles the case where the index is not built yet or FAISS is not
    installed in the current environment.
    """

    def __init__(
        self,
        index_path: Optional[str] = None,
        chunks_records: Optional[List[dict]] = None,
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
        ef_search: int = 64,
    ):
        self.index_path = Path(index_path) if index_path else None
        self.chunks_records = chunks_records or []
        self.embedding_model_name = embedding_model_name
        self.ef_search = ef_search
        self.index = None
        self._model = None

        if faiss is not None and self.index_path and self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            if hasattr(self.index, "hnsw"):
                self.index.hnsw.efSearch = self.ef_search

    @property
    def is_ready(self) -> bool:
        return (
            faiss is not None
            and self.index is not None
            and len(self.chunks_records) > 0
        )

    def _get_model(self):
        if SentenceTransformer is None:
            raise RuntimeError(
                "sentence-transformers is not installed. Install it to encode queries."
            )
        if self._model is None:
            self._model = SentenceTransformer(self.embedding_model_name, device="cpu")
        return self._model

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if not self.is_ready or not query or not query.strip():
            return []

        model = self._get_model()
        q_vec = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        k = min(top_k, len(self.chunks_records), self.index.ntotal)
        if k <= 0:
            return []

        scores, indices = self.index.search(q_vec, k)
        results: List[RetrievedChunk] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks_records):
                continue
            rec = self.chunks_records[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=str(rec.get("chunk_id", f"chunk_{idx}")),
                    paper_id=str(rec.get("paper_id", "unknown_paper")),
                    title=str(rec.get("title", "Untitled Paper")),
                    section_path=str(rec.get("section_path", "Unknown Section")),
                    page=rec.get("page"),
                    text=str(rec.get("text", "")),
                    score=float(score),
                )
            )

        return results


WEB_SEARCH_BACKENDS = ("auto", "bing", "duckduckgo", "brave")


def free_web_search(query: str, max_results: int = 4) -> List[WebSearchResult]:
    """Perform a free web search using DuckDuckGo (`ddgs`) without paid API keys.

    Returns structured results or an empty list if `ddgs` is unavailable or fails.
    """
    if DDGS is None or not query or not query.strip():
        return []

    results: List[WebSearchResult] = []
    raw_items = []
    # Free search engines often refuse bursts of queries, so try several before giving up.
    for backend in WEB_SEARCH_BACKENDS:
        try:
            with DDGS() as ddgs:
                raw_items = ddgs.text(query.strip(), max_results=max_results, backend=backend)
        except Exception as exc:
            logger.warning("Web search warning (%s): %s", backend, exc)
            raw_items = []
        if raw_items:
            break

    for item in raw_items or []:
        title = str(item.get("title") or "Untitled result").strip()
        url = str(item.get("href") or "").strip()
        snippet = str(item.get("body") or "").strip()
        # Some search backends return relative redirect links; skip them.
        if url and not url.startswith(("http://", "https://")):
            continue
        if title or snippet:
            results.append(WebSearchResult(title=title, url=url, snippet=snippet))
    return results


def route_query(
    question: str,
    retriever: Optional[BaseRetriever] = None,
    kb_score_threshold: float = 0.55,
    top_k: int = 5,
    enable_web_search: bool = True,
    web_max_results: int = 4,
    allow_llm_fallback_without_kb: bool = True,
    scope_override: Optional[ScopeResult] = None,
) -> RouteDecision:
    """Route a user question through scope check, RAG KB retrieval, and fallbacks.

    Outcomes:
    - ``out_of_scope``: Question is outside AI research scope -> fixed reply.
    - ``knowledge_base``: RAG retriever is ready and returned chunks >= threshold.
    - ``web_search``: KB not ready or below threshold, web search returned hits.
    - ``llm_direct``: KB is not connected yet and no web results (temporary preview mode).
    - ``insufficient_evidence``: KB IS ready, but neither KB nor web search found evidence.
    """
    scope = scope_override if scope_override is not None else check_scope(question)

    if not scope.in_scope:
        return RouteDecision(
            outcome="out_of_scope",
            reason=scope.reason,
            scope=scope,
            reply_text=scope.fixed_reply or out_of_scope_reply(question),
        )

    kb_ready = retriever is not None and retriever.is_ready
    kb_chunks: List[RetrievedChunk] = []
    top_kb_score: Optional[float] = None

    if kb_ready:
        kb_chunks = retriever.retrieve(question, top_k=top_k)
        if kb_chunks:
            top_kb_score = max(chunk.score for chunk in kb_chunks)
            relevant_chunks = [c for c in kb_chunks if c.score >= kb_score_threshold]
            if relevant_chunks:
                return RouteDecision(
                    outcome="knowledge_base",
                    reason=f"Matched knowledge base (top score={top_kb_score:.4f})",
                    scope=scope,
                    kb_chunks=relevant_chunks,
                    top_kb_score=top_kb_score,
                )

    web_results: List[WebSearchResult] = []
    if enable_web_search:
        web_results = free_web_search(question, max_results=web_max_results)

    if web_results:
        reason = (
            "Knowledge base not ready; using web search fallback"
            if not kb_ready
            else f"Knowledge base score below threshold ({top_kb_score}); using web search fallback"
        )
        return RouteDecision(
            outcome="web_search",
            reason=reason,
            scope=scope,
            kb_chunks=kb_chunks,
            web_results=web_results,
            top_kb_score=top_kb_score,
        )

    if not kb_ready and allow_llm_fallback_without_kb:
        return RouteDecision(
            outcome="llm_direct",
            reason="RAG knowledge base is not connected yet; using direct Qwen AI response",
            scope=scope,
            top_kb_score=top_kb_score,
        )

    return RouteDecision(
        outcome="insufficient_evidence",
        reason="No sufficient evidence found in knowledge base or web search",
        scope=scope,
        kb_chunks=kb_chunks,
        top_kb_score=top_kb_score,
        reply_text=insufficient_evidence_reply(question),
    )


def format_routed_response(decision: RouteDecision) -> str:
    """Format a RouteDecision into a clear response with explicit source attribution."""
    if decision.outcome == "out_of_scope":
        return decision.reply_text or FIXED_OUT_OF_SCOPE_REPLY

    if decision.outcome == "insufficient_evidence":
        return decision.reply_text or (
            "I do not have enough verified evidence to answer this question reliably."
        )

    if decision.outcome == "knowledge_base":
        if not decision.kb_chunks:
            return "I do not have enough verified evidence in the knowledge base to answer this question."

        lines: List[str] = [
            "Relevant evidence found in the collection:",
        ]
        citations: List[str] = []

        for idx, chunk in enumerate(decision.kb_chunks, start=1):
            page_str = f"p. {chunk.page}" if chunk.page is not None else "page N/A"
            lines.append(f"- ({idx}) {chunk.text}")
            citations.append(
                f"[{idx}] {chunk.title} ({chunk.paper_id}) | {chunk.section_path} | {page_str}"
            )

        lines.append("\nCitations:")
        lines.extend(citations)
        return "\n".join(lines)

    if decision.outcome == "web_search":
        if not decision.web_results:
            return (
                "I do not have enough verified evidence from the knowledge base or search "
                "to give a reliable answer to this question."
            )

        lines = [
            "[Source: External Web Search Fallback — not from the local AI Scholar collection]",
            "Findings from search results:",
        ]
        sources: List[str] = []

        for idx, item in enumerate(decision.web_results, start=1):
            snippet_clean = item.snippet or "No summary snippet available."
            lines.append(f"- ({idx}) {snippet_clean}")
            url_part = f" — {item.url}" if item.url else ""
            sources.append(f"[{idx}] {item.title}{url_part}")

        lines.append("\nWeb Sources:")
        lines.extend(sources)
        return "\n".join(lines)

    if decision.outcome == "llm_direct":
        return decision.reply_text or ""

    return "I do not have enough verified evidence to answer this question."


if __name__ == "__main__":
    sample_questions = [
        "How do vision-language models reduce hallucination in 2025-2026 papers?",
        "How do I bake a chocolate cake with two eggs?",
        "What is the weather in Kafr El-Sheikh tomorrow?",
        "Compare RAG evaluation benchmarks on scientific PDFs.",
    ]
    for q in sample_questions:
        dec = route_query(q, retriever=None, enable_web_search=False)
        print(f"Q: {q}\n -> outcome={dec.outcome} | reason={dec.reason}")
        if dec.reply_text:
            print(f" -> reply={dec.reply_text}")
        print("-" * 60)
