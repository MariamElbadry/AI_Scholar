"""Prepare the shared papers and local model for the authenticated Windows app."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "575ea4d1c1e64177009e666eee3c46765ab550913c1b6fda86616789543bc919"
TEAM_FILE = "https://drive.google.com/file/d/1M0_cNEfebk4NjSTEJXi9U-r2h9vk3wuU/view"
OLLAMA = "http://127.0.0.1:11434/api/"


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != DIGEST:
        raise ValueError("The paper file does not match the verified team copy. "
                         "Check the file or move the existing copy aside before retrying.")


def drive_file_id(source):
    url = urlsplit(source)
    if url.scheme != "https" or url.netloc != "drive.google.com":
        raise ValueError("Use an HTTPS Google Drive file link or a local file path.")
    match = re.fullmatch(r"/file/d/([\w-]+)(?:/view|/preview)?/?", url.path)
    if match:
        return match[1]
    if url.path in ("/open", "/uc"):
        value = parse_qs(url.query).get("id", [""])[0]
        if re.fullmatch(r"[\w-]+", value):
            return value
    raise ValueError("Use the link to chunks.jsonl itself, not a Drive folder.")


def download(file_id, target):
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    print("Downloading the team paper collection...", flush=True)
    with urlopen(url, timeout=120) as response, target.open("xb") as output:
        if response.headers.get_content_type() == "text/html":
            raise ValueError("Drive returned a sign-in or confirmation page.")
        total = 0
        while block := response.read(1024 * 1024):
            total += len(block)
            if total > 297643775:
                raise ValueError("The file exceeds the verified collection size.")
            output.write(block)
            if total % (32 * 1024 * 1024) == 0:
                print(f"Downloaded {total // (1024 * 1024)} MiB...", flush=True)


def ensure_papers(target, source):
    if target.exists():
        verify(target)
        print("Using verified local papers.")
        return
    source = source or TEAM_FILE
    source = source.strip().strip('"')
    if not source:
        raise ValueError("A paper file is required for first setup.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        candidate = Path(staging) / "chunks.jsonl"
        if "://" in source:
            try:
                download(drive_file_id(source), candidate)
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Drive download failed: {exc}. Pass -Chunks with a local copy.") from exc
        else:
            origin = Path(source).expanduser()
            if not origin.is_file():
                raise ValueError("Local file not found. Check the chunks.jsonl path.")
            shutil.copyfile(origin, candidate)
        verify(candidate)
        # Same filesystem. Windows rename fails if a concurrent setup got there first.
        if os.name == "nt":
            candidate.rename(target)
        else:
            os.link(candidate, target)
    print("Verified and saved the paper collection.")


def ensure_model(model):
    try:
        with urlopen(OLLAMA + "tags", timeout=10) as response:
            names = {entry["name"] for entry in json.load(response)["models"]}
    except OSError as exc:
        raise RuntimeError("Start Ollama for Windows, then run setup again.") from exc
    if model in names or model + ":latest" in names:
        print(f"Using installed model {model}.")
        return
    print(f"Downloading {model} with Ollama. This may take several minutes.", flush=True)
    request = Request(OLLAMA + "pull", data=json.dumps({"model": model, "stream": True}).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        last = None
        for line in response:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError(event["error"])
            status = event.get("status")
            if status == "success":
                return
            if status and status != last:
                print(status, flush=True)
                last = status
    raise RuntimeError("Ollama stopped before the download finished. Retry setup.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv
    from scripts import retrieval

    load_dotenv(ROOT / ".env")
    source = args.chunks or os.getenv("AI_SCHOLAR_CHUNKS_SOURCE")
    if os.getenv("AI_SCHOLAR_FAISS_INDEX") or os.getenv("AI_SCHOLAR_CHUNKS_PATH"):
        raise ValueError("Custom indexes are configured. Use the manual account launch "
                         "or clear both FAISS settings for the shared team collection.")
    ensure_papers(retrieval.CHUNKS, source)
    ensure_model(os.getenv("AI_SCHOLAR_MODEL", "qwen3:4b-instruct"))
    retrieval.KB.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(retrieval.CACHE, timeout=60)) as db:
        count = retrieval.prepare(db)
    print(f"Search ready for {count:,} passages.")


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Setup failed: {exc or 'cancelled'}", file=sys.stderr)
        sys.exit(1)
