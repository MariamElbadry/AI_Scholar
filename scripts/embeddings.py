"""Export BGE-M3 embeddings for one completed chunk batch."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from hashlib import sha256
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
shared_folder = os.environ.get("AI_SCHOLAR_KNOWLEDGE_BASE_DIR")
KNOWLEDGE_BASE_DIR = (
    Path(shared_folder).expanduser().resolve()
    if shared_folder else ROOT / "knowledge_base"
)
EXPORT_DIR = KNOWLEDGE_BASE_DIR / "embeddings"
MODEL_NAME = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DIMENSION = 1024
SETTINGS = {
    "model": MODEL_NAME,
    "revision": MODEL_REVISION,
    "dimensions": str(DIMENSION),
    "normalized": "true",
    "dtype": "<f4",
}

SCHEMA = f"""
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,
    text_hash TEXT NOT NULL,
    record TEXT NOT NULL,
    vector BLOB NOT NULL CHECK (length(vector) = {DIMENSION * 4})
);
"""

def encode_texts(model, texts, batch_size=32):
    import numpy as np

    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="<f4")


def export_embeddings(chunks_path, output_path, model, batch_size):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as staging_dir:
        staging = Path(staging_dir) / output_path.name
        total = 0
        with closing(sqlite3.connect(staging)) as db, db, chunks_path.open(encoding="utf-8-sig") as source:
            db.executescript(SCHEMA)
            db.executemany("INSERT INTO settings VALUES (?, ?)", SETTINGS.items())
            records = (json.loads(line) for line in source if line.strip())
            for batch in batched(records, batch_size):
                texts = [record["embedding_text"] for record in batch]
                vectors = encode_texts(model, texts, batch_size)
                if vectors.shape != (len(batch), DIMENSION):
                    raise ValueError(f"Unexpected vector batch shape: {vectors.shape}")
                db.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                    [(record["chunk_id"], sha256(text.encode("utf-8")).hexdigest(),
                      json.dumps(record, ensure_ascii=False), vector.tobytes())
                     for record, text, vector in zip(batch, texts, vectors, strict=True)],
                )
                total += len(batch)
                if total % (batch_size * 32) == 0:
                    print(f"Encoded {total:,} chunks", flush=True)
            if not total:
                raise ValueError("The chunks file is empty.")
        staging.replace(output_path)
    print(f"Published {total:,} embeddings to {output_path}")


def load_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)
    if model.get_sentence_embedding_dimension() != DIMENSION:
        raise ValueError("The model returned an unexpected embedding dimension.")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True, help="Assigned batch number")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch < 1 or args.batch_size < 1:
        parser.error("--batch and --batch-size must be positive.")
    chunks_path = ROOT / "data" / "chunks" / f"batch-{args.batch}.jsonl"
    if not chunks_path.is_file():
        parser.error(f"Finish chunking first: {chunks_path}")
    output_path = EXPORT_DIR / f"batch-{args.batch}.sqlite3"
    model = load_model()
    print(f"Embedding {chunks_path} on {model.device}", flush=True)
    export_embeddings(chunks_path, output_path, model, args.batch_size)


if __name__ == "__main__":
    main()
