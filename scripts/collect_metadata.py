"""Collect OpenAlex metadata candidates for screening using Python's standard library."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def atomic_write(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def fetch_page(params, api_key):
    headers = {"User-Agent": "AI-Scholar-Metadata-Collector/0.1"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = Request("https://api.openalex.org/works?" + urlencode(params), headers=headers)
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"OpenAlex returned HTTP {error.code}. Check API access and configuration.") from None
            retry_after = error.headers.get("Retry-After", "")
            delay = min(float(retry_after), 60) if retry_after.isdigit() else 2 ** attempt
        except (URLError, TimeoutError):
            delay = 2 ** attempt
        if attempt == 3:
            raise RuntimeError("OpenAlex request failed after four attempts. Rerun to resume.")
        time.sleep(delay)


def normalize(work):
    doi = (work.get("doi") or "").lower().strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
    abstract_words = {}
    for word, positions in (work.get("abstract_inverted_index") or {}).items():
        for position in positions:
            abstract_words[position] = word
    locations = []
    for location in work.get("locations") or []:
        locations.append({
            "landing_page_url": location.get("landing_page_url"),
            "pdf_url": location.get("pdf_url"),
            "is_oa": location.get("is_oa"),
            "license": location.get("license"),
            "version": location.get("version"),
        })
    return {
        "paper_id": "openalex:" + work["id"].rsplit("/", 1)[-1],
        "doi": doi or None,
        "source_ids": {"openalex": [work["id"]]},
        "title": work.get("display_name"),
        "abstract": " ".join(abstract_words[p] for p in sorted(abstract_words)) or None,
        "authors": [a["author"].get("display_name") for a in work.get("authorships") or []],
        "publication_date": work.get("publication_date"),
        "source_updated_at": work.get("updated_date"),
        "publication_type": work.get("type"),
        "is_retracted": work.get("is_retracted", False),
        "referenced_works": work.get("referenced_works") or [],
        "locations": locations,
        "content_status": "metadata_only",
        "screening_status": "unreviewed",
        "topic_ids": [],
        "retrieval_matches": [],
    }


def collect(config, output, limit, selected_topic=None):
    output.mkdir(parents=True, exist_ok=True)
    raw_dir = output / "raw"
    raw_dir.mkdir(exist_ok=True)
    records_path = output / "candidates.jsonl"
    state_path = output / "sync_state.json"
    records = []
    if records_path.exists():
        records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state and not records_path.exists():
        raise ValueError("sync_state.json exists without candidates.jsonl. Restore the matching candidates file.")
    by_source = {source_id: r for r in records for source_id in r["source_ids"]["openalex"]}
    by_doi = {r["doi"]: r for r in records if r.get("doi")}
    api_key = os.environ.get("OPENALEX_API_KEY", "")
    topics = config["topics"]
    if selected_topic:
        topics = [t for t in topics if t["topic_id"] == selected_topic]
        if not topics:
            raise ValueError(f"Unknown topic: {selected_topic}")
    filters = []
    if config.get("publication_year_from") is not None:
        filters.append(f"from_publication_date:{config['publication_year_from']}-01-01")
    if config.get("publication_year_to") is not None:
        filters.append(f"to_publication_date:{config['publication_year_to']}-12-31")
    for topic in topics:
        topic_id = topic["topic_id"]
        count = sum(topic_id in r["topic_ids"] for r in records)
        for phrase in topic["search_phrases"]:
            if count >= limit:
                break
            search_id = hashlib.sha256(json.dumps([topic_id, phrase, filters]).encode()).hexdigest()
            checkpoint = state.get(search_id, {"cursor": "*"})
            cursor = checkpoint["cursor"]
            while cursor and count < limit:
                if cursor != "*" and not api_key:
                    print(f"{topic_id}: API key needed for the next page of this query. Trying other phrases.")
                    break
                params = {"search": phrase, "cursor": cursor, "per_page": min(100, limit - count)}
                if filters:
                    params["filter"] = ",".join(filters)
                payload = fetch_page(params, api_key)
                page_id = hashlib.sha256(json.dumps([search_id, cursor, params["per_page"]]).encode()).hexdigest()
                raw_file = raw_dir / f"{page_id}.json"
                atomic_write(raw_file, json.dumps(payload, ensure_ascii=False))
                fetched_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                for work in payload["results"]:
                    incoming = normalize(work)
                    record = by_source.get(work["id"]) or by_doi.get(incoming["doi"])
                    if record is None:
                        record = incoming
                        record["first_collected_at"] = fetched_at
                        records.append(record)
                    else:
                        # Retain aliases if OpenAlex has multiple records for a DOI.
                        if work["id"] not in record["source_ids"]["openalex"]:
                            record["source_ids"]["openalex"].append(work["id"])
                    by_source[work["id"]] = record
                    if incoming["doi"]:
                        by_doi[incoming["doi"]] = record
                    if topic_id not in record["topic_ids"]:
                        record["topic_ids"].append(topic_id)
                        count += 1
                    match = {"topic_id": topic_id, "source": "openalex", "search_phrase": phrase, "raw_file": str(raw_file.relative_to(output))}
                    if match not in record["retrieval_matches"]:
                        record["retrieval_matches"].append(match)
                # Save records before the cursor. A crash can replay a page safely.
                atomic_write(records_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
                next_cursor = payload["meta"].get("next_cursor")
                if not payload["results"] or next_cursor == cursor:
                    next_cursor = None
                state[search_id] = {"cursor": next_cursor, "last_success_at": fetched_at}
                atomic_write(state_path, json.dumps(state, indent=2))
                cursor = next_cursor
                print(f"{topic_id}: {count}/{limit} unique metadata candidates (unreviewed)", flush=True)
                time.sleep(1)
        if count < limit:
            print(f"{topic_id}: stopped at {count}/{limit}. Searches exhausted or pagination requires an API key.")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "topics.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--limit", type=int, default=200, help="Unique unreviewed candidates per topic, not a screened-paper quota")
    parser.add_argument("--topic", help="Collect only this topic_id")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    ids = [t["topic_id"] for t in config["topics"]]
    if not ids or len(ids) != len(set(ids)):
        parser.error("Config must have nonempty, unique topic IDs")
    collect(config, args.output, args.limit, args.topic)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Collection stopped: {error}", file=sys.stderr)
        sys.exit(1)
