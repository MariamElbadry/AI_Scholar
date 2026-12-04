"""Collect up to 40,000 unique 2025-2026 AI papers from OpenAlex as metadata."""

import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MAX_PAPERS = 40_000
YEARS = (2025, 2026)
AI_CONTEXT = '("machine learning" OR "artificial intelligence")'
RESEARCH_AREAS = {
    "artificial_intelligence": '"artificial intelligence"',
    "nlp": (
        '"natural language processing" OR "large language model" OR "machine translation" '
        'OR "retrieval augmented generation" OR "transformer language model"'
    ),
    "computer_vision": (
        '"computer vision" OR "object detection" OR "semantic segmentation" '
        'OR "convolutional neural network" OR "convolutional neural networks" OR "vision transformer"'
    ),
    "machine_learning": (
        '"machine learning" OR "deep learning" OR "reinforcement learning" '
        'OR "self supervised learning" OR "federated learning"'
    ),
    "generative_ai": (
        '"generative artificial intelligence" OR "generative AI" OR "diffusion model" '
        'OR "generative adversarial network" OR "text to image generation"'
    ),
    "robotics": f'(robotics OR "robot learning" OR "autonomous robots") AND {AI_CONTEXT}',
    "ai_healthcare": f'(healthcare OR clinical OR "medical imaging") AND {AI_CONTEXT}',
    "ai_industry": f'(manufacturing OR industrial OR "predictive maintenance") AND {AI_CONTEXT}',
    "ai_literature_digital_humanities": (
        '("literary analysis" OR "digital humanities" OR "computational literary studies") '
        f'AND {AI_CONTEXT}'
    ),
    "ai_education": f'(education OR "intelligent tutoring system" OR "learning analytics") AND {AI_CONTEXT}',
    "ai_finance": f'(finance OR "credit scoring" OR "financial fraud detection") AND {AI_CONTEXT}',
    "ai_agriculture": f'(agriculture OR "precision farming" OR "crop monitoring") AND {AI_CONTEXT}',
    "ai_energy": f'("renewable energy" OR "smart grid" OR "electricity demand forecasting") AND {AI_CONTEXT}',
    "speech_audio_ai": (
        '"automatic speech recognition" OR "neural speech synthesis" '
        f'OR (("speaker diarization" OR "audio classification") AND {AI_CONTEXT})'
    ),
    "multimodal_ai": (
        '"multimodal AI" OR "multimodal large language model" OR "vision language model" '
        'OR "audio language model" OR "multimodal machine learning"'
    ),
    "trustworthy_explainable_ai": (
        '"explainable AI" OR "trustworthy AI" '
        f'OR (("model interpretability" OR "algorithmic fairness") AND {AI_CONTEXT})'
    ),
}

SELECT_FIELDS = ",".join((
    "id", "doi", "display_name", "abstract_inverted_index", "authorships",
    "publication_date", "updated_date", "type", "is_retracted",
    "referenced_works", "locations", "topics",
))


def save_records(path, records):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def fetch_page(params, api_key):
    headers = {
        "User-Agent": "AI-Scholar-Metadata-Collector/0.2",
        "Authorization": "Bearer " + api_key,
    }
    request = Request("https://api.openalex.org/works?" + urlencode(params), headers=headers)
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"OpenAlex returned HTTP {error.code}. Check API access and configuration.") from None
            retry_after = error.headers.get("Retry-After", "")
            delay = min(float(retry_after), 300) if retry_after.isdigit() else 2 ** attempt
        except (URLError, TimeoutError):
            delay = 2 ** attempt
        if attempt == 3:
            raise RuntimeError("OpenAlex request failed after four attempts. Check your API usage and rerun to continue.")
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


def works(year, area, query, api_key):
    start, end = f"{year}-01-01", f"{year}-12-31"
    params = {
        "search.title_and_abstract": query,
        "filter": f"from_publication_date:{start},to_publication_date:{end},type:article|review|preprint",
        "select": SELECT_FIELDS,
        "per_page": 100,
        "cursor": "*",
    }
    seen_cursors = set()
    while params["cursor"]:
        seen_cursors.add(params["cursor"])
        payload = fetch_page(params, api_key)
        if payload["meta"].get("timed_out"):
            raise RuntimeError(f"OpenAlex returned an incomplete page for {area} ({year}).")
        if not payload["results"]:
            break
        for work in payload["results"]:
            publication_date = work.get("publication_date") or ""
            if start <= publication_date <= end:
                yield work
        next_cursor = payload["meta"].get("next_cursor")
        if next_cursor in seen_cursors:
            raise RuntimeError(f"OpenAlex repeated a cursor for {area} ({year}).")
        params["cursor"] = next_cursor


def collect(output, limit, api_key):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "candidates.jsonl"
    records = []
    if path.exists():
        with path.open(encoding="utf-8") as existing:
            records = [json.loads(line) for line in existing if line.strip()]
    if any(not (r.get("publication_date") or "").startswith(("2025-", "2026-"))
           for r in records):
        raise ValueError("The output contains records outside 2025-2026. Choose a fresh --output directory.")
    if len(records) > limit:
        raise ValueError("The output already exceeds --limit. Choose a fresh --output directory.")

    source_ids = {work_id for r in records for work_id in r["source_ids"]["openalex"]}
    dois = {r["doi"] for r in records if r.get("doi")}
    streams = deque(
        (year, area, query, works(year, area, query, api_key))
        for area, query in RESEARCH_AREAS.items()
        for year in YEARS
    )
    saved_count = len(records)

    try:
        while streams and len(records) < limit:
            year, area, query, stream = streams.popleft()
            work = next(stream, None)
            if work is None:
                continue
            streams.append((year, area, query, stream))
            record = normalize(work)
            doi = record["doi"]
            duplicate = work["id"] in source_ids or (doi is not None and doi in dois)
            source_ids.add(work["id"])
            if doi:
                dois.add(doi)
            if duplicate:
                continue

            record["topic_ids"] = [
                topic["id"].rsplit("/", 1)[-1] for topic in work.get("topics") or []
            ]
            record["retrieval_matches"] = [{
                "source": "openalex",
                "research_area": area,
                "publication_year": year,
                "search_phrase": query,
            }]
            record["first_collected_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            records.append(record)
            if len(records) - saved_count >= 1_000:
                save_records(path, records)
                saved_count = len(records)
                print(f"Saved {saved_count:,}/{limit:,} unique candidates.", flush=True)
    finally:
        if len(records) != saved_count or not path.exists():
            save_records(path, records)

    by_year = Counter(r["publication_date"][:4] for r in records)
    by_area = Counter(r["retrieval_matches"][0]["research_area"] for r in records
                      if r.get("retrieval_matches") and "research_area" in r["retrieval_matches"][0])
    print(f"{len(records):,}/{limit:,} unique candidates in {path}")
    print("By year: " + ", ".join(f"{year}={by_year[str(year)]:,}" for year in YEARS))
    print("By discovery area: " + ", ".join(f"{area}={by_area[area]:,}" for area in RESEARCH_AREAS))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--limit", type=int, default=MAX_PAPERS, help="Maximum total unique candidates")
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_PAPERS:
        parser.error(f"--limit must be between 1 and {MAX_PAPERS:,}")
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if not api_key:
        parser.error("Set OPENALEX_API_KEY before running the collector.")
    collect(args.output, args.limit, api_key)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Collection stopped: {error}", file=sys.stderr)
        sys.exit(1)
