"""Acquire openly available PDFs from the OpenAlex candidate collection."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import io
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
VERSION_ORDER = {"publishedVersion": 0, "acceptedVersion": 1, "submittedVersion": 2}
RETRYABLE = {408, 429, 500, 502, 503, 504}
CHUNK = 64 * 1024


class InvalidPDF(Exception):
    pass


def http_url(url):
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
        return (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                and parsed.username is None and parsed.password is None)
    except ValueError:
        return False


class HTTPOnlyRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not http_url(newurl):
            raise URLError("Redirect to unsupported URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = build_opener(HTTPOnlyRedirects())


def pdf_locations(record):
    ranked = sorted(
        (location for location in record.get("locations") or []
         if location.get("is_oa") is True and http_url(location.get("pdf_url"))),
        key=lambda location: VERSION_ORDER.get(location.get("version"), 3),
    )
    seen = set()
    for location in ranked:
        url = location["pdf_url"]
        if url not in seen:
            seen.add(url)
            yield location


def pdf_fingerprint(path):
    with path.open("rb") as pdf:
        return fingerprint(pdf)


def fingerprint(pdf):
    digest = hashlib.sha256()
    pdf.seek(0)
    if not re.match(rb"%PDF-[0-9]\.[0-9](?:\r|\n)", pdf.read(16)):
        raise InvalidPDF("Missing PDF header")
    size = pdf.seek(0, os.SEEK_END)
    pdf.seek(max(0, size - 4096))
    ending = re.search(rb"startxref\s+(\d{1,20})\s+%%EOF\s*\Z", pdf.read())
    if not ending or not 0 < int(ending[1]) < size:
        raise InvalidPDF("Missing or invalid PDF trailer")
    pdf.seek(int(ending[1]))
    if not re.match(rb"(?:xref\b|\d+\s+\d+\s+obj\b)", pdf.read(64)):
        raise InvalidPDF("Invalid PDF cross-reference offset")
    pdf.seek(0)
    for chunk in iter(lambda: pdf.read(CHUNK), b""):
        digest.update(chunk)
    return size, digest.hexdigest()


def receive(url, output, timeout, max_bytes, budget):
    request = Request(url, headers={"User-Agent": "AI-Scholar PDF acquisition/1.0",
                                    "Accept": "application/pdf"})
    deadline = time.monotonic() + budget
    with OPENER.open(request, timeout=timeout) as response:
        if response.status != 200:
            raise InvalidPDF(f"Unexpected HTTP status {response.status}")
        expected = response.headers.get("Content-Length")
        expected = int(expected) if expected and expected.isascii() and expected.isdecimal() else None
        if expected is not None and expected > max_bytes:
            raise InvalidPDF("Response exceeds size limit")
        size = 0
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("Download exceeded time limit")
            chunk = response.read1(CHUNK)
            if not chunk:
                break
            if not size and not chunk.startswith(b"%PDF-"):
                chunk += response.read(max(0, 5 - len(chunk)))
                if not chunk.startswith(b"%PDF-"):
                    raise InvalidPDF("Response is missing a PDF header")
            size += len(chunk)
            if size > max_bytes:
                raise InvalidPDF("Response exceeds size limit")
            output.write(chunk)
        if expected is not None and size != expected:
            raise HTTPException("Incomplete response body")
        size, digest = fingerprint(output)
        return response.geturl(), size, digest


def download(url, target, timeout, max_bytes, budget, memory):
    if memory:
        output = io.BytesIO()
        result = receive(url, output, timeout, max_bytes, budget)
        output.seek(0)
        return (*result, output)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".download-",
                                     suffix=".part", delete=False) as output:
        staging = Path(output.name)
        try:
            result = receive(url, output, timeout, max_bytes, budget)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            os.replace(staging, target)
            return (*result, None)
        finally:
            output.close()
            staging.unlink(missing_ok=True)


def retry_delay(header, attempt):
    delay = 2 ** attempt
    if header:
        try:
            delay = max(delay, int(header))
        except ValueError:
            try:
                delay = max(delay, (parsedate_to_datetime(header)
                                    - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return delay


def fetch(url, target, args, memory):
    for attempt in range(args.retries + 1):
        try:
            return download(url, target, args.timeout, args.max_mib * 1024 ** 2,
                            args.download_seconds, memory), None, False
        except HTTPError as error:
            try:
                message = f"HTTP {error.code}"
                transient = error.code in RETRYABLE
                delay = retry_delay(error.headers.get("Retry-After"), attempt) if transient else 0
            finally:
                error.close()
        except InvalidPDF as error:
            return None, str(error), False
        except (URLError, HTTPException, TimeoutError, ConnectionError) as error:
            message = str(error)
            transient = True
            delay = 2 ** attempt
        if not transient or attempt == args.retries or delay > 60:
            return None, message, transient
        time.sleep(delay)


def pdf_relative_path(paper_id):
    filename = hashlib.sha256(paper_id.encode("utf-8")).hexdigest() + ".pdf"
    return f"pdfs/{filename[:2]}/{filename}"


def acquire(record, destination, args, drive):
    paper_id = record["paper_id"]
    relative = pdf_relative_path(paper_id)
    target = destination / relative
    attempts = []
    transient_failure = False
    result = dict(paper_id=paper_id, outcome="no_open_pdf", url=None, final_url=None,
                  version=None, relative_path=None, size=None, sha256=None, attempts=attempts)
    for location in pdf_locations(record):
        url, version = location["pdf_url"], location.get("version")
        if drive is None:
            target.parent.mkdir(parents=True, exist_ok=True)
        fetched, error, transient = fetch(url, target, args, memory=drive is not None)
        attempts.append(dict(url=url, version=version, error=error))
        if fetched:
            final_url, size, digest, media = fetched
            result.update(outcome="downloaded", url=url, final_url=final_url, version=version,
                          relative_path=relative, size=size, sha256=digest)
            if drive is not None:
                with media:
                    drive.upload(result, target.name, media)
            break
        transient_failure |= transient
        result.update(url=url, version=version,
                      outcome="retryable_failure" if transient_failure else "unavailable")
    return result


def candidates(path):
    records = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            paper_id = record["paper_id"]
            if not isinstance(paper_id, str) or not paper_id or paper_id in records:
                raise ValueError(f"Invalid or duplicate paper_id at line {line_number}")
            records[paper_id] = record
    return records


def downloaded_matches(result, destination):
    try:
        return pdf_fingerprint(destination / result["relative_path"]) == (
            result["size"], result["sha256"])
    except (FileNotFoundError, InvalidPDF):
        return False


def can_resume(result, destination, args):
    if result["outcome"] == "downloaded":
        return downloaded_matches(result, destination)
    return result["outcome"] in {"no_open_pdf", "unavailable"} and not args.retry_unavailable


@contextmanager
def destination_lock(destination):
    # The OS releases this lock on exit, including after an interrupted run.
    with (destination / ".acquisition.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def outside_checkout(path):
    if path.is_relative_to(ROOT):
        return False
    existing = next(parent for parent in (path, *path.parents) if parent.is_dir())
    git = subprocess.run(["git", "-C", str(existing), "rev-parse", "--is-inside-work-tree"],
                         capture_output=True, text=True, check=False)
    return git.stdout.strip() != "true"


def run(records, destination, args, drive=None):
    counts = Counter()
    with destination_lock(destination), closing(sqlite3.connect(destination / "manifest.sqlite3")) as db:
        if drive is not None:
            drive = drive()
            drive.attach(db)
        db.execute("""CREATE TABLE IF NOT EXISTS acquisition (
            paper_id TEXT PRIMARY KEY,
            result TEXT NOT NULL
        )""")
        for index, (paper_id, record) in enumerate(records.items(), 1):
            saved = db.execute("SELECT result FROM acquisition WHERE paper_id = ?",
                               (paper_id,)).fetchone()
            result = json.loads(saved[0]) if saved else None
            if drive is not None:
                result = drive.resume(paper_id, result)
            if result is None or (result["outcome"] != "uploaded"
                                  and not can_resume(result, destination, args)):
                result = acquire(record, destination, args, drive)
            serialized = json.dumps(result)
            if not saved or serialized != saved[0]:
                with db:
                    db.execute("INSERT OR REPLACE INTO acquisition VALUES (?, ?)",
                               (paper_id, serialized))
                    if drive is not None and result["outcome"] == "uploaded":
                        db.execute("DELETE FROM drive_pending WHERE paper_id = ?", (paper_id,))
            counts[result["outcome"]] += 1
            if args.validate_drive_upload and drive.validated_upload:
                print(f"Verified Drive upload: {result['drive_file_url']}", flush=True)
                return counts
            if index % 100 == 0:
                print(f"Processed {index:,}/{len(records):,}", flush=True)
    if args.validate_drive_upload:
        raise RuntimeError("No new eligible PDF was uploaded. Drive write access remains unverified.")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=ROOT / "data/candidates.jsonl")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--destination", type=Path,
                        help="Existing writable output directory outside Git")
    mode.add_argument("--drive-folder", help="Existing Google Drive folder link")
    mode.add_argument("--new-drive-folder", action="store_true",
                      help="Create or resume AI Scholar PDFs in My Drive root")
    drive_action = parser.add_mutually_exclusive_group()
    drive_action.add_argument("--check-drive", action="store_true",
                        help="Check OAuth account and folder metadata without acquiring PDFs")
    drive_action.add_argument("--validate-drive-upload", action="store_true",
                              help="Try one new eligible PDF in the selected Drive folder, then stop")
    parser.add_argument("--drive-state", type=Path, help="Local state directory outside Git")
    parser.add_argument("--drive-client", type=Path, help="Desktop OAuth client JSON outside Git")
    parser.add_argument("--retries", type=int, default=2, help="Additional attempts per URL")
    parser.add_argument("--timeout", type=float, default=20, help="Socket timeout in seconds")
    parser.add_argument("--download-seconds", type=float, default=180,
                        help="Per-attempt download time budget")
    parser.add_argument("--max-mib", type=int, default=100, help="Maximum size per PDF")
    parser.add_argument("--retry-unavailable", action="store_true",
                        help="Revisit records with no usable PDF after refreshing metadata")
    args = parser.parse_args()
    if not (0 <= args.retries <= 5 and args.timeout > 0
            and args.download_seconds > 0 and args.max_mib > 0):
        parser.error("Use 0 to 5 retries and positive time and size limits")
    if (args.check_drive or args.validate_drive_upload) and not args.drive_folder:
        parser.error("Drive checks require --drive-folder")
    drive = None
    if args.drive_folder or args.new_drive_folder:
        from functools import partial
        from drive_acquisition import DriveDestination, folder_reference
        if not args.drive_state or not args.drive_client:
            parser.error("Drive mode requires --drive-state and --drive-client")
        state = args.drive_state.resolve()
        client = args.drive_client.resolve()
        if not client.is_file() or not outside_checkout(client.parent) or not outside_checkout(state):
            parser.error("Place the OAuth client file and Drive state outside Git")
        if args.new_drive_folder:
            records = candidates(args.candidates)
            setup = (state / "my-drive-root").resolve()
            if not outside_checkout(setup):
                parser.error("New-folder state must be outside Git")
            setup.mkdir(parents=True, exist_ok=True)
            try:
                with destination_lock(setup):
                    target = DriveDestination(client, setup, None, None)
                destination = (state / target.folder).resolve()
                if not outside_checkout(destination):
                    parser.error("Folder manifest must be outside Git")
                destination.mkdir(parents=True, exist_ok=True)
                print(f"Drive folder: https://drive.google.com/drive/folders/{target.folder}", flush=True)
                counts = run(records, destination, args, lambda: target)
            except RuntimeError as error:
                parser.exit(1, f"Acquisition stopped: {error}\n")
            print(json.dumps(dict(sorted(counts.items())), indent=2))
            return
        try:
            folder, resource_key = folder_reference(args.drive_folder)
        except ValueError as error:
            parser.error(str(error))
        destination = state / folder
        if not outside_checkout(destination.resolve()):
            parser.error("Drive state directory must be outside Git")
        if args.check_drive:
            try:
                DriveDestination(client, destination, folder, resource_key, check_only=True)
            except RuntimeError as error:
                parser.exit(1, f"Drive check failed: {error}\n")
            return
        destination.mkdir(parents=True, exist_ok=True)
        drive = partial(DriveDestination, client, destination, folder, resource_key,
                        validate_upload=args.validate_drive_upload)
    else:
        destination = args.destination.resolve()
    if not destination.is_dir() or not outside_checkout(destination):
        parser.error("Destination must be an existing directory outside a Git checkout")
    try:
        counts = run(candidates(args.candidates), destination, args, drive)
    except RuntimeError as error:
        parser.exit(1, f"Acquisition stopped: {error}\n")
    print(json.dumps(dict(sorted(counts.items())), indent=2))


if __name__ == "__main__":
    main()
