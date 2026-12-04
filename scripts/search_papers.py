"""Build and query a local lexical index of paper chunks."""

import argparse
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

CHUNK_DIR = Path(__file__).resolve().parents[1] / "data" / "chunks"
DEFAULT_INDEX = CHUNK_DIR / "search.sqlite3"


def evidence(record):
    if record["kind"] == "text":
        return " ".join(record["text"].split())
    if record["kind"] == "table":
        rows = []
        for row in record["table"]["rows"]:
            cells = [" ".join(cell.split()) if cell is not None else "" for cell in row]
            if any(cells):
                rows.append(" | ".join(cells))
        return "\n".join(rows)
    raise ValueError(f"Unknown chunk kind: {record['kind']!r}")


def build_index(chunks, index):
    if chunks.resolve() == index.resolve():
        raise ValueError("The chunks and index must be different files.")
    index.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=index.parent, suffix=".sqlite3", delete=False) as file:
        staging = Path(file.name)

    counts = Counter()
    sources = set()
    chunk_ids = set()
    try:
        with closing(sqlite3.connect(staging)) as db, db:
            db.execute("""
                CREATE VIRTUAL TABLE chunks USING fts5(
                    body, chunk_id UNINDEXED, kind UNINDEXED, source_id UNINDEXED,
                    source_name UNINDEXED, source_url UNINDEXED, page UNINDEXED
                )
            """)
            with chunks.open(encoding="utf-8") as records:
                for line_number, line in enumerate(records, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        chunk_id = record["chunk_id"]
                        if chunk_id in chunk_ids:
                            raise ValueError(f"Duplicate chunk ID: {chunk_id}")
                        source_id = record["source_id"]
                        kind = record["kind"]
                        db.execute(
                            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (evidence(record), chunk_id, kind, source_id,
                             record["source_name"], record["source_url"], record["page"]),
                        )
                        chunk_ids.add(chunk_id)
                        sources.add(source_id)
                        counts[kind] += 1
                    except (KeyError, TypeError, AttributeError, ValueError) as error:
                        raise ValueError(f"{chunks}:{line_number}: {error}") from error
            if not counts:
                raise ValueError(f"No chunk records found in {chunks}")
        staging.replace(index)
    finally:
        staging.unlink(missing_ok=True)
    print(f"Indexed {counts['text']} text chunks and {counts['table']} tables "
          f"from {len(sources)} papers in {index}")


def retrieve_evidence(index, query, limit):
    # Extract words, then quote each one so FTS operators are treated as text.
    words = dict.fromkeys(re.findall(r"[^\W_]+", query.lower()))
    if not words:
        raise ValueError("Enter a query containing at least one letter or number.")
    match = " OR ".join(f'"{word}"' for word in words)
    with closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return db.execute("""
            SELECT snippet(chunks, 0, '[', ']', ' ... ', 40) AS snippet,
                   source_name, source_url, page, kind, chunk_id, source_id, body
            FROM chunks
            WHERE chunks MATCH ?
            ORDER BY bm25(chunks), chunk_id
            LIMIT ?
        """, (match, limit)).fetchall()

def search_index(index, query, limit):
    results = retrieve_evidence(index, query, limit)
    if not results:
        print("No matching evidence.")
    for rank, row in enumerate(results, 1):
        snippet, name, url, page, kind, chunk_id = row[:6]
        print(f"{rank}. {name} | PDF page {page} | {kind}")
        print(f"   Source: {url}")
        print(f"   Chunk: {chunk_id}")
        for line in snippet.splitlines():
            print(f"   {line}")
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build or replace the index")
    build.add_argument("--chunks", type=Path, default=CHUNK_DIR / "chunks.jsonl")
    build.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    search = commands.add_parser("search", help="Rank matching evidence with BM25")
    search.add_argument("query", help="Search text, in quotes if it contains spaces")
    search.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    search.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    try:
        if args.command == "build":
            build_index(args.chunks, args.index)
        else:
            if args.limit < 1:
                search.error("--limit must be at least 1")
            search_index(args.index, args.query, args.limit)
    except (OSError, ValueError, sqlite3.Error) as error:
        if str(error) == "no such module: fts5":
            parser.exit(1, "This Python installation needs SQLite with FTS5 enabled.\n")
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

