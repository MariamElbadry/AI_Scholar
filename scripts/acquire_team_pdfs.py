"""Download team PDF batches into a locally synced shared folder."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

from acquire_pdfs import (
    ROOT, acquire, can_resume, candidates, destination_lock, outside_checkout,
    downloaded_matches, pdf_locations, pdf_relative_path,
)


BATCHES = 4
OUTCOMES = {"downloaded", "no_open_pdf", "unavailable", "retryable_failure"}
REPORT_FIELDS = (
    "snapshot_sha256", "batch", "paper_id", "title", "doi", "publication_date",
    "has_open_pdf_link", "open_pdf_url", "status", "pdf_url", "final_pdf_url",
    "pdf_path", "last_attempt_utc", "attempted_by", "error",
)


def snapshot_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def batch_slice(count, batch):
    size, remainder = divmod(count, BATCHES)
    start = (batch - 1) * size + min(batch - 1, remainder)
    return slice(start, start + size + (batch <= remainder))


@contextmanager
def atomic_output(path, encoding="utf-8"):
    with tempfile.NamedTemporaryFile(mode="w", encoding=encoding, newline="",
                                     dir=path.parent, prefix=f".{path.name}-",
                                     suffix=".tmp", delete=False) as output:
        staging = Path(output.name)
        try:
            yield output
            output.flush()
            os.fsync(output.fileno())
            output.close()
            staging.replace(path)
        finally:
            output.close()
            staging.unlink(missing_ok=True)


def local_lock(path):
    # Google Drive synchronization is not a distributed lock.
    key = hashlib.sha256(os.path.normcase(str(path)).encode("utf-8")).hexdigest()
    directory = Path(tempfile.gettempdir()) / "ai-scholar-team-locks" / key
    directory.mkdir(parents=True, exist_ok=True)
    return destination_lock(directory)


def load_team(path, shared, initialize):
    manifest_path = shared / "team_snapshot.json"
    if not initialize and not manifest_path.is_file():
        raise ValueError("Wait for the coordinator to initialize and sync team_snapshot.json.")
    expected = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    checksum = snapshot_hash(path)
    if expected is not None and expected.get("sha256") != checksum:
        raise ValueError("candidates.jsonl differs from the team's fixed snapshot.")
    records = list(candidates(path).values())
    if snapshot_hash(path) != checksum:
        raise ValueError("candidates.jsonl changed during reading. Wait for sync and retry.")
    if not records:
        raise ValueError("The candidate snapshot is empty.")
    manifest = {"version": 1, "sha256": checksum, "candidates": len(records), "batches": BATCHES}
    if expected is None:
        with atomic_output(manifest_path) as output:
            json.dump(manifest, output, indent=2)
    elif expected != manifest:
        raise ValueError("Team snapshot manifest settings do not match.")
    return records, checksum


def result_path(destination, paper_id):
    pdf_path = Path(pdf_relative_path(paper_id))
    return destination / "state" / pdf_path.parent.name / pdf_path.with_suffix(".json").name


def read_result(path, paper_id, checksum):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise ValueError(f"Invalid acquisition state in {path}") from error
    if (not isinstance(result, dict) or result.get("paper_id") != paper_id or result.get("snapshot_sha256") != checksum
            or result.get("outcome") not in OUTCOMES):
        raise ValueError(f"Unexpected acquisition state in {path}")
    if result["outcome"] == "downloaded" and (
        result.get("relative_path") != pdf_relative_path(paper_id)
        or not isinstance(result.get("size"), int)
        or not isinstance(result.get("sha256"), str)
    ):
        raise ValueError(f"Invalid downloaded PDF state in {path}")
    return result


def run_batch(records, destination, checksum, args):
    counts = Counter()
    destination.mkdir(exist_ok=True)
    with local_lock(destination):
        for index, record in enumerate(records, 1):
            paper_id = record["paper_id"]
            path = result_path(destination, paper_id)
            result = read_result(path, paper_id, checksum)
            if result is None or not can_resume(result, destination, args):
                attempted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                result = acquire(record, destination, args, drive=None)
                result.update(snapshot_sha256=checksum, last_attempt_utc=attempted_at,
                              attempted_by=args.member)
                path.parent.mkdir(parents=True, exist_ok=True)
                with atomic_output(path) as output:
                    json.dump(result, output, ensure_ascii=False)
            counts[result["outcome"]] += 1
            if index % 100 == 0 or index == len(records):
                print(f"Batch {args.batch}: processed {index:,}/{len(records):,}", flush=True)
    return counts


def csv_value(value):
    # OpenAlex strings and team names are data even when a spreadsheet opens the CSV.
    if isinstance(value, str) and (
        value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value
    return value


def export_report(records, shared, checksum):
    report = shared / "pdf_reference.csv"
    counts = Counter()
    with local_lock(report), atomic_output(report, encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for batch in range(1, BATCHES + 1):
            destination = shared / f"batch-{batch}"
            for record in records[batch_slice(len(records), batch)]:
                paper_id = record["paper_id"]
                location = next(pdf_locations(record), None)
                result = read_result(result_path(destination, paper_id), paper_id, checksum) or {}
                status = result.get("outcome", "pending")
                pdf_path = None
                errors = [item["error"] for item in result.get("attempts", []) if item.get("error")]
                if status == "downloaded":
                    if downloaded_matches(result, destination):
                        pdf_path = f"batch-{batch}/{result['relative_path']}"
                    else:
                        status = "retryable_failure"
                        errors.append("PDF missing or failed fingerprint verification in this synced folder")
                counts[status] += 1
                row = dict(
                    snapshot_sha256=checksum, batch=batch, paper_id=paper_id,
                    title=record.get("title"), doi=record.get("doi"),
                    publication_date=record.get("publication_date"),
                    has_open_pdf_link="yes" if location else "no",
                    open_pdf_url=location["pdf_url"] if location else None,
                    status=status, pdf_url=result.get("url"), final_pdf_url=result.get("final_url"),
                    pdf_path=pdf_path, last_attempt_utc=result.get("last_attempt_utc"),
                    attempted_by=result.get("attempted_by"), error=" | ".join(errors),
                )
                writer.writerow({key: csv_value(value) for key, value in row.items()})
    return report, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path, help="Existing synced team folder outside Git")
    parser.add_argument("--candidates", type=Path, default=ROOT / "data/candidates.jsonl")
    action = parser.add_subparsers(dest="action", required=True)
    action.add_parser("init", help="Pin the team's candidate snapshot and print batch sizes")
    download = action.add_parser("download", help="Download or resume one assigned batch")
    download.add_argument("--batch", type=int, required=True, choices=range(1, BATCHES + 1))
    download.add_argument("--member", required=True, help="Team name or initials for new attempts")
    download.add_argument("--retry-unavailable", action="store_true")
    download.add_argument("--retries", type=int, choices=range(6), default=2)
    download.add_argument("--timeout", type=float, default=20)
    download.add_argument("--download-seconds", type=float, default=180)
    download.add_argument("--max-mib", type=int, default=100)
    action.add_parser("report", help="Export the shared PDF reference CSV")
    args = parser.parse_args()
    shared = args.shared.resolve()
    if not shared.is_dir() or not outside_checkout(shared):
        parser.error("Use an existing synced team folder outside Git.")
    if args.action == "download" and not (
        args.member.strip() and args.timeout > 0 and args.download_seconds > 0 and args.max_mib > 0
    ):
        parser.error("Use a nonempty member name and positive time and size limits.")
    try:
        if args.action == "init":
            with local_lock(shared / "team_snapshot.json"):
                records, checksum = load_team(args.candidates, shared, initialize=True)
            print(f"Snapshot SHA-256: {checksum}")
            for batch in range(1, BATCHES + 1):
                selection = batch_slice(len(records), batch)
                print(f"Batch {batch}: {selection.stop - selection.start:,} candidates")
            return
        records, checksum = load_team(args.candidates, shared, initialize=False)
        if args.action == "download":
            counts = run_batch(records[batch_slice(len(records), args.batch)],
                               shared / f"batch-{args.batch}", checksum, args)
        else:
            report, counts = export_report(records, shared, checksum)
            print(report)
        print(json.dumps(dict(sorted(counts.items())), indent=2))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Team acquisition stopped: {error}\n")


if __name__ == "__main__":
    main()
