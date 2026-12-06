"""Merge finished embedding exports into one team HNSW index, or search it."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

if __package__:
    from .embeddings import DIMENSION, EXPORT_DIR, KNOWLEDGE_BASE_DIR, SCHEMA, SETTINGS, encode_texts, load_model
else:
    from embeddings import DIMENSION, EXPORT_DIR, KNOWLEDGE_BASE_DIR, SCHEMA, SETTINGS, encode_texts, load_model

DATABASE = KNOWLEDGE_BASE_DIR / "team.sqlite3"


def build_hnsw(database_path):
    import faiss
    import numpy as np

    with closing(sqlite3.connect(database_path, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM vector_index WHERE slot = 1").fetchone():
            print("Using the saved HNSW index.")
            return
        graph = faiss.IndexHNSWFlat(DIMENSION, 32, faiss.METRIC_INNER_PRODUCT)
        graph.hnsw.efConstruction = 120
        chunk_ids = []
        cursor = db.execute("SELECT chunk_id, vector FROM chunks ORDER BY chunk_id")
        while rows := cursor.fetchmany(2048):
            vectors = np.frombuffer(b"".join(vector for _, vector in rows), dtype="<f4")
            graph.add(vectors.reshape(len(rows), DIMENSION))
            chunk_ids.extend(chunk_id for chunk_id, _ in rows)
        if not chunk_ids:
            raise ValueError("Build the knowledge base before creating its HNSW index.")
        db.execute(
            "INSERT INTO vector_index VALUES (1, ?, ?, ?)",
            (uuid4().hex, faiss.serialize_index(graph).tobytes(), json.dumps(chunk_ids)),
        )
    print(f"Saved HNSW index for {len(chunk_ids):,} chunks.")




def build_team_database(export_dir, database_path):
    batch_files = sorted(
        path for path in export_dir.glob("batch-*.sqlite3")
        if path.is_file() and re.fullmatch(r"batch-[0-9]+[.]sqlite3", path.name)
    )
    if not batch_files:
        raise FileNotFoundError(f"No finished batch exports in {export_dir}")

    database_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=database_path.parent) as staging_dir:
        staging = Path(staging_dir) / database_path.name
        with closing(sqlite3.connect(staging)) as db, db:
            db.executescript(SCHEMA + """
                CREATE TABLE vector_index (
                    slot INTEGER PRIMARY KEY CHECK (slot = 1),
                    revision TEXT NOT NULL,
                    graph BLOB NOT NULL,
                    chunk_ids TEXT NOT NULL
                );
            """)
            db.executemany("INSERT INTO settings VALUES (?, ?)", SETTINGS.items())
            for path in batch_files:
                print(f"Importing {path.name}", flush=True)
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as batch:
                    settings = dict(batch.execute("SELECT key, value FROM settings"))
                    if settings != SETTINGS:
                        raise ValueError(f"Embedding settings do not match in {path.name}.")
                    rows = batch.execute("SELECT chunk_id, text_hash, record, vector FROM chunks")
                    if not (block := rows.fetchmany(1024)):
                        raise ValueError(f"Empty batch export: {path.name}")
                    while block:
                        for chunk_id, text_hash, record, vector in block:
                            inserted = db.execute(
                                "INSERT INTO chunks VALUES (?, ?, ?, ?) ON CONFLICT(chunk_id) DO NOTHING",
                                (chunk_id, text_hash, record, vector),
                            ).rowcount
                            if not inserted:
                                prior_hash, = db.execute(
                                    "SELECT text_hash FROM chunks WHERE chunk_id = ?", (chunk_id,)
                                ).fetchone()
                                if prior_hash != text_hash:
                                    raise ValueError(f"Conflicting chunk {chunk_id} in {path.name}.")
                        block = rows.fetchmany(1024)
        build_hnsw(staging)
        staging.replace(database_path)
    print(f"Published {len(batch_files)} batches to {database_path}")


def search_hnsw(database_path, query, top_k=5, ef_search=64):
    import faiss
    import numpy as np

    if top_k < 1 or ef_search < 1:
        raise ValueError("top_k and ef_search must be positive.")
    with closing(sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT graph, chunk_ids FROM vector_index WHERE slot = 1").fetchone()
        if row is None:
            raise RuntimeError("Build the team index first.")
        blob, labels = row
        graph = faiss.deserialize_index(np.frombuffer(blob, dtype=np.uint8))
        chunk_ids = json.loads(labels)
        graph.hnsw.efSearch = max(ef_search, top_k)
        scores, labels = graph.search(query.reshape(1, -1), min(top_k, graph.ntotal))
        results = []
        for score, label in zip(scores[0], labels[0], strict=True):
            if label >= 0:
                record, = db.execute(
                    "SELECT record FROM chunks WHERE chunk_id = ?", (chunk_ids[label],)
                ).fetchone()
                results.append((float(score), json.loads(record)))
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Search the published database instead of building it")
    args = parser.parse_args()
    if args.query is None:
        build_team_database(EXPORT_DIR, DATABASE)
        return
    if not args.query.strip():
        parser.error("--query must contain text.")
    if not DATABASE.is_file():
        parser.error(f"Build the team index first: {DATABASE}")
    query = encode_texts(load_model(), [args.query])[0]
    for score, passage in search_hnsw(DATABASE, query):
        print(f"{score:.3f} | {passage['title']} | PDF page {passage['page']}")
        print(passage["source_url"] or passage["doi"] or passage["source_name"])
        print(passage["text"][:450])
        print()


if __name__ == "__main__":
    main()
