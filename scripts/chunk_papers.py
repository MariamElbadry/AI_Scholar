"""Convert parsed paper JSON files to page-local text and table records."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile



ROOT = Path(__file__).resolve().parents[1]
MAX_CHARS = 1600
OVERLAP = 200
BOUNDARIES = (
    re.compile(r"\n[^\S\n]*\n+"),
    re.compile(r"""[.!?]["'”’)]*\s+"""),
    re.compile(r"\s+"),
)


def text_chunks(text):
    """Yield half-open character offsets into the original page text."""
    if not text.strip():
        return

    start = 0
    while start < len(text):
        end = min(start + MAX_CHARS, len(text))
        if end < len(text):
            window = text[start + MAX_CHARS // 2:end]
            for pattern in BOUNDARIES:
                matches = list(pattern.finditer(window))
                if matches:
                    end = start + MAX_CHARS // 2 + matches[-1].end()
                    break

        yield start, end
        if end == len(text):
            break

        # Prefer starting the overlap at a word boundary.
        overlap_start = end - OVERLAP
        space = re.search(r"\s+", text[overlap_start:end])
        start = overlap_start
        if space and space.end() < OVERLAP:
            start += space.end()


def page_selector(value):
    source_id, _, page = value.rpartition(":")
    if not source_id or not re.fullmatch(r"[1-9][0-9]*", page):
        raise argparse.ArgumentTypeError("Use SOURCE_ID:PAGE with a one-based page number.")
    return source_id, int(page)


def write_chunks(inputs, destination, exclusions):
    counts = Counter()
    seen_sources = set()
    unmatched = set(exclusions)

    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                            dir=destination.parent, suffix=".tmp", delete=False) as output:
        staging = Path(output.name)
        try:
            for path in inputs:
                try:
                    paper = json.loads(path.read_text(encoding="utf-8"))
                    source = {key: paper[key] for key in ("source_id", "source_name", "source_url")}
                    source_id = source["source_id"]
                    if not isinstance(source_id, str) or not source_id or source_id in seen_sources:
                        raise ValueError(f"Invalid or duplicate source ID {source_id!r}")
                    seen_sources.add(source_id)
                    seen_pages = set()

                    for page in paper["pages"]:
                        number = page["page"]
                        if type(number) is not int or number < 1 or number in seen_pages:
                            raise ValueError(f"Invalid or duplicate page number {number!r}")
                        seen_pages.add(number)
                        counts["pages"] += 1
                        selector = (source_id, number)
                        unmatched.discard(selector)
                        if page["needs_ocr"]:
                            counts["needs_ocr"] += 1
                            print(f"Needs OCR: {source_id}:{number} ({source['source_name']})")
                        if selector in exclusions:
                            counts["excluded"] += 1
                            print(f"Excluded: {source_id}:{number} ({source['source_name']})")
                        if page["needs_ocr"] or selector in exclusions:
                            continue

                        metadata = {**source, "page": number}
                        prefix = f"{source_id}:p{number}"
                        page_text = page["text"]
                        for index, (start, end) in enumerate(text_chunks(page_text), 1):
                            record = {**metadata, "chunk_id": f"{prefix}:text:{index}",
                                      "kind": "text", "text": page_text[start:end],
                                      "start_char": start, "end_char": end}
                            output.write(json.dumps(record, ensure_ascii=False) + "\n")
                            counts["text"] += 1

                        for index, table in enumerate(page["tables"], 1):
                            record = {**metadata, "chunk_id": f"{prefix}:table:{index}",
                                      "kind": "table", "table": table}
                            output.write(json.dumps(record, ensure_ascii=False) + "\n")
                            counts["table"] += 1
                except (KeyError, TypeError, AttributeError, ValueError) as error:
                    raise ValueError(f"{path}: {error}") from error

            if unmatched:
                selectors = ", ".join(f"{source}:{page}" for source, page in sorted(unmatched))
                raise ValueError(f"Exclusions did not match any input page: {selectors}")

            output.close()
            staging.replace(destination)
        finally:
            output.close()
            staging.unlink(missing_ok=True)

    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "parsed",
                        help="Directory of parsed JSON files (default: data/parsed)")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "chunks",
                        help="Directory for chunks.jsonl (default: data/chunks)")
    parser.add_argument("--exclude-page", type=page_selector, action="append", default=[],
                        metavar="SOURCE_ID:PAGE", help="Skip a page. Repeat for multiple pages.")
    args = parser.parse_args()
    try:
        inputs = sorted(args.input.glob("*.json"))
        if not inputs:
            raise ValueError(f"No JSON files found in {args.input}")
        args.output.mkdir(parents=True, exist_ok=True)
        destination = args.output / "chunks.jsonl"
        counts = write_chunks(inputs, destination, set(args.exclude_page))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(f"Read {len(inputs)} papers, {counts['pages']} pages. "
          f"Skipped pages flagged needs_ocr: {counts['needs_ocr']}. "
          f"Explicit exclusions: {counts['excluded']}.")
    print(f"Wrote {counts['text']} text chunks and {counts['table']} tables to {destination}")


if __name__ == "__main__":
    main()
