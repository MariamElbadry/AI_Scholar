import json
import sqlite3
from hashlib import sha256

import numpy as np
import pytest

from scripts import retrieval

PAPERS = [
    ("p1", "Arabic dialect sentiment", "Sentiment of Egyptian tweets across several dialects."),
    ("p2", "Dialect translation", "Translating Gulf Arabic social media posts into English."),
    ("p3", "Entity recognition", "Named entities in Levantine posts and news comments."),
]


def _vector(slot):
    vector = np.zeros(1024, dtype="<f4")
    vector[slot] = 1
    return vector


def _setup(tmp_path, monkeypatch, settings=None, stale=()):
    chunks = tmp_path / "chunks.jsonl"
    records = []
    for paper, title, text in PAPERS:
        records.append({"chunk_id": paper + "::c0", "source_id": paper, "title": title,
                        "text": text, "embedding_text": title + "\n" + text})
    chunks.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
    database = tmp_path / "batch.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE chunks (chunk_id TEXT, text_hash TEXT, record TEXT, vector BLOB)")
        db.executemany("INSERT INTO settings VALUES (?, ?)",
                       (settings or retrieval.BGE_SETTINGS).items())
        for slot, record in enumerate(records):
            digest = sha256(record["embedding_text"].encode()).hexdigest()
            if record["chunk_id"] in stale:
                digest = "old"
            db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                       (record["chunk_id"], digest, "{}", _vector(slot).tobytes()))
    db.close()
    monkeypatch.setattr(retrieval, "CHUNKS", chunks)
    monkeypatch.setattr(retrieval, "KB", tmp_path)
    monkeypatch.setattr(retrieval, "CACHE", tmp_path / "cache.db")
    monkeypatch.setattr(retrieval, "_bge", {"key": None, "vectors": None, "rows": None,
                                            "encoder": None})
    monkeypatch.setenv("SCHOLAR_BGE_DB", str(database))
    monkeypatch.delenv("SCHOLAR_EMBED_MODEL", raising=False)
    monkeypatch.delenv("SCHOLAR_RERANKER", raising=False)
    # These tests cover ranking; keep the team's relevance floor out of the way.
    monkeypatch.setenv("AI_SCHOLAR_LOCAL_MIN_RELEVANCE", "0.01")


@pytest.fixture
def encode_as(monkeypatch):
    def use(slot):
        monkeypatch.setattr(retrieval, "bge_encode", lambda question: _vector(slot))
    return use


def test_dense_search_finds_paper_without_shared_words(tmp_path, monkeypatch, encode_as):
    _setup(tmp_path, monkeypatch)
    encode_as(1)
    results, mode = retrieval.search("ترجمة اللهجات")
    assert mode == "Hybrid search"
    assert results[0]["source_id"] == "p2"


def test_hybrid_fuses_keyword_and_dense_rankings(tmp_path, monkeypatch, encode_as):
    _setup(tmp_path, monkeypatch)
    encode_as(2)
    results, mode = retrieval.search("Egyptian sentiment")
    assert mode == "Hybrid search"
    assert {r["source_id"] for r in results[:2]} == {"p1", "p3"}


def test_stale_vectors_are_skipped(tmp_path, monkeypatch, encode_as):
    _setup(tmp_path, monkeypatch, stale={"p2::c0"})
    encode_as(1)
    results, _ = retrieval.search("ترجمة")
    assert "p2" not in {r["source_id"] for r in results}


def test_reranker_reorders_candidates(tmp_path, monkeypatch, encode_as):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("SCHOLAR_RERANKER", "true")
    encode_as(0)
    best = {"p3": 0.9, "p2": 0.4, "p1": 0.1}
    monkeypatch.setattr(retrieval, "rerank",
                        lambda q, items: [best[item["source_id"]] for item in items])
    results, mode = retrieval.search("Egyptian Gulf Levantine")
    assert mode.endswith("+ reranker")
    assert [r["source_id"] for r in results] == ["p3", "p2", "p1"]
    assert [r["number"] for r in results] == [1, 2, 3]
    assert results[0]["relevance"] == 0.9


def test_reranker_failure_keeps_search_results(tmp_path, monkeypatch, encode_as):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("SCHOLAR_RERANKER", "true")
    encode_as(0)

    def broken(question, items):
        raise OSError("model missing")

    monkeypatch.setattr(retrieval, "rerank", broken)
    results, mode = retrieval.search("Egyptian sentiment")
    assert results[0]["source_id"] == "p1"
    assert "reranker" not in mode


def test_wrong_model_falls_back_to_keywords(tmp_path, monkeypatch, encode_as):
    _setup(tmp_path, monkeypatch, settings={**retrieval.BGE_SETTINGS, "model": "other"})
    encode_as(1)
    results, mode = retrieval.search("Egyptian sentiment")
    assert mode == "Keyword search (vector fallback)"
    assert results[0]["source_id"] == "p1"
