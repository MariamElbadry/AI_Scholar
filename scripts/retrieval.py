"""Local retrieval. SQLite rowid = zero-based JSONL / NumPy position + 1.

Each result carries a ``relevance`` score between 0 and 1. It is what decides
whether a passage may be shown as evidence at all; ``rank_score`` (reciprocal
rank fusion) only orders the candidates. Before, the router compared
``rank_score`` against a threshold of 0, which every passage passes, so
unrelated papers always came back as evidence.
"""
import json
import logging
import math
import os
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data/chunks/chunks.jsonl"
KB = ROOT / "knowledge_base"
CACHE = KB / "chat-fts-v1.sqlite3"
LOCK = threading.Lock()
STOP = set("what which who where when why how does do did are is was were have has had a an the this that these those of in on to from with for and or by can you me about explain summarize compare studies papers research ما هو هي في من على عن كيف هل التي".split())

# Passages this short carry no usable evidence (table fragments, stray captions).
# The team collection has 732 of them; they are dropped here rather than rebuilt.
MIN_PASSAGE_CHARS = 40
MAX_QUERY_TOKENS = 24


def ollama(endpoint, **payload):
    request = Request("http://127.0.0.1:11434/api/" + endpoint,
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def signature():
    stat = CHUNKS.stat()
    return stat.st_size, stat.st_mtime_ns


def prepare(db):
    stamp = signature()
    db.execute("CREATE TABLE IF NOT EXISTS corpus(bytes, modified, rows)")
    state = db.execute("SELECT * FROM corpus").fetchone()
    if state and state[:2] == stamp:
        return state[2]
    print("Building local keyword cache from chunks.jsonl...", flush=True)
    db.execute("BEGIN IMMEDIATE")
    db.execute("DROP TABLE IF EXISTS terms")
    db.execute("DROP TABLE IF EXISTS offsets")
    db.execute("CREATE VIRTUAL TABLE terms USING fts5(title, body, content='')")
    db.execute("CREATE TABLE offsets(id INTEGER PRIMARY KEY, position INTEGER)")
    count = position = 0
    with CHUNKS.open("rb") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                count += 1
                db.execute("INSERT INTO offsets VALUES (?,?)", (count, position))
                db.execute("INSERT INTO terms(rowid,title,body) VALUES (?,?,?)",
                           (count, item.get("title"), item["text"]))
            position += len(line)
    if not count or signature() != stamp:
        raise ValueError("Empty or changing corpus")
    db.execute("DELETE FROM corpus")
    db.execute("INSERT INTO corpus VALUES (?,?,?)", (*stamp, count))
    db.commit()
    print(f"Keyword cache ready: {count} chunks", flush=True)
    return count


def dense(question, model, count):
    """Return [(rowid, cosine)] for the closest embeddings."""
    import numpy as np
    matrix = np.load(KB / "embeddings/embeddings.npy", mmap_mode="r", allow_pickle=False)
    query = np.asarray(ollama("embed", model=model, input=question)["embeddings"][0],
                       dtype=np.float32)
    if query.ndim != 1 or matrix.shape != (count, query.size) or not np.linalg.norm(query):
        raise ValueError("Incompatible embedding shape or empty query")
    query /= np.linalg.norm(query)
    scores = np.empty(count, dtype=np.float32)
    for start in range(0, count, 4096):
        block = matrix[start:start + 4096]
        norms = np.sqrt(np.einsum("ij,ij->i", block, block))
        scores[start:start + len(block)] = (block @ query) / np.maximum(norms, 1e-12)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite similarities")
    order = scores.argsort()[::-1][:40]
    return [(int(index) + 1, float(scores[index])) for index in order]


def query_tokens(question):
    return list(dict.fromkeys(t for t in re.findall(r"[^\W_]+", question.lower())
                              if len(t) > 1 and t not in STOP))[:MAX_QUERY_TOKENS]


def _token_patterns(tokens):
    return {token: re.compile(r"\b" + re.escape(token) + r"\b") for token in tokens}


def _token_weights(db, tokens):
    """Inverse document frequency, so rare query terms count more than 'model'."""
    total = db.execute("SELECT rows FROM corpus").fetchone()[0]
    weights = {}
    for token in tokens:
        seen = db.execute("SELECT count(*) FROM terms WHERE terms MATCH ?",
                          (f'"{token}"',)).fetchone()[0]
        weights[token] = 1 + math.log((total + 1) / (seen + 1))
    return weights


def _coverage(item, weights, patterns):
    """Share of the question's weight that the passage actually contains."""
    total = sum(weights.values())
    if not total:
        return 0.0
    haystack = f"{item.get('title') or ''} {item.get('text') or ''}".lower()
    matched = sum(weight for token, weight in weights.items()
                  if patterns[token].search(haystack))
    return matched / total


def local_min_relevance():
    value = float(os.getenv("AI_SCHOLAR_LOCAL_MIN_RELEVANCE", "0.55"))
    if not 0 < value <= 1:
        raise ValueError("AI_SCHOLAR_LOCAL_MIN_RELEVANCE must be in (0, 1]")
    return value


def search(question, limit=5):
    minimum = local_min_relevance()
    tokens = query_tokens(question)
    KB.mkdir(parents=True, exist_ok=True)
    with LOCK, closing(sqlite3.connect(CACHE)) as db:
        count = prepare(db)
        rankings = []
        similarities = {}
        mode = "Keyword search"
        if tokens:
            match = " OR ".join(f'"{token}"' for token in tokens)
            rankings.append([row[0] for row in db.execute(
                "SELECT rowid FROM terms WHERE terms MATCH ? ORDER BY bm25(terms,3,1) LIMIT 40",
                (match,))])
        model = os.getenv("SCHOLAR_EMBED_MODEL")
        if model:
            try:
                closest = dense(question, model, count)
                rankings.append([key for key, _ in closest])
                similarities = dict(closest)
                mode = "Hybrid search" if tokens else "Vector search"
            except Exception:
                logging.exception("Vector retrieval unavailable")
                mode = "Keyword search (vector fallback)"
        weights = _token_weights(db, tokens) if tokens else {}
        patterns = _token_patterns(tokens)
        scores = {}
        for ranking in rankings:
            for rank, key in enumerate(ranking):
                scores[key] = scores.get(key, 0) + 1 / (60 + rank)
        results, seen = [], {}
        with CHUNKS.open("rb") as stream:
            for key in sorted(scores, key=scores.get, reverse=True):
                stream.seek(db.execute("SELECT position FROM offsets WHERE id=?", (key,)).fetchone()[0])
                item = json.loads(stream.readline())
                paper = item.get("source_id") or item["chunk_id"]
                if seen.get(paper, 0) >= 2 or len(item["text"].strip()) < MIN_PASSAGE_CHARS:
                    continue
                relevance = max(_coverage(item, weights, patterns), similarities.get(key, 0.0))
                if relevance < minimum:
                    continue
                seen[paper] = seen.get(paper, 0) + 1
                source = {k: item.get(k) for k in ("source_url", "doi",
                          "publication_year", "page_start", "page_end", "page", "section")}
                title = (item.get("title") or "").strip()
                if not title or title in (paper, item["chunk_id"]):
                    title = "Untitled paper"
                source.update(chunk_id=item["chunk_id"], source_id=paper, rank_score=scores[key],
                              relevance=relevance,
                              title=title[:220],
                              text=item["text"].strip()[:1100], number=len(results)+1)
                results.append(source)
                if len(results) >= limit:
                    break
        return results, mode
