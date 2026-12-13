"""Offline installer tests. Never touch real models, accounts or research files."""
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
from email.message import Message

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import retrieval, setup_accounts as setup


@pytest.fixture
def collection(tmp_path, monkeypatch):
    payload = json.dumps({"title": "Example", "text": "Example research."}).encode()
    monkeypatch.setattr(setup, "DIGEST", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(retrieval, "CHUNKS", tmp_path / "data" / "chunks.jsonl")
    monkeypatch.setattr(retrieval, "KB", tmp_path / "kb")
    monkeypatch.setattr(retrieval, "CACHE", tmp_path / "kb" / "index.db")
    return payload


def test_default_drive_and_cache_reuse(collection, monkeypatch, tmp_path):
    calls = []

    def request(url, **kwargs):
        calls.append(url)
        assert setup.drive_file_id(setup.TEAM_FILE) in url
        response = io.BytesIO(collection)
        response.headers = Message()
        response.headers["Content-Type"] = "application/octet-stream"
        return response

    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(setup, "urlopen", request)
    monkeypatch.setattr(setup, "ensure_model", lambda model: None)
    monkeypatch.setattr(sys, "argv", ["setup_accounts.py"])
    for var in ("AI_SCHOLAR_FAISS_INDEX", "AI_SCHOLAR_CHUNKS_PATH", "AI_SCHOLAR_CHUNKS_SOURCE"):
        monkeypatch.delenv(var, raising=False)
    setup.main()
    stamp = retrieval.CACHE.stat().st_mtime_ns
    setup.main()
    assert len(calls) == 1
    assert retrieval.CACHE.stat().st_mtime_ns == stamp
    with sqlite3.connect(retrieval.CACHE) as db:
        assert db.execute("SELECT count(*) FROM terms WHERE terms MATCH 'example'").fetchone() == (1,)
    db.close()


def test_existing_mismatch_and_local_copy(collection, tmp_path):
    target = retrieval.CHUNKS
    local = tmp_path / "local file.jsonl"
    local.write_bytes(b"bad")
    with pytest.raises(ValueError):
        setup.ensure_papers(target, str(local))
    assert not target.exists()
    local.write_bytes(collection)
    setup.ensure_papers(target, str(local))
    assert target.read_bytes() == local.read_bytes()
    target.write_bytes(b"keep")
    with pytest.raises(ValueError):
        setup.ensure_papers(target, str(local))
    assert target.read_bytes() == b"keep"


def test_drive_errors(collection, monkeypatch):
    with pytest.raises(ValueError):
        setup.drive_file_id("https://drive.google.com/drive/folders/example")
    response = io.BytesIO(b"<html>Login</html>")
    response.headers = Message()
    response.headers["Content-Type"] = "text/html"
    monkeypatch.setattr(setup, "urlopen", lambda *a, **kw: response)
    with pytest.raises(RuntimeError, match="Drive download failed"):
        setup.ensure_papers(retrieval.CHUNKS, None)
    assert not retrieval.CHUNKS.exists()


def test_model_reuse_pull_and_interruption(monkeypatch):
    calls = []
    replies = iter([b'{"models":[{"name":"example:latest"}]}',
                    b'{"models":[]}', b'{"status":"success"}',
                    b'{"models":[]}', b'{"status":"pulling"}'])

    def request(url, **kwargs):
        calls.append(url)
        return io.BytesIO(next(replies))

    monkeypatch.setattr(setup, "urlopen", request)
    setup.ensure_model("example")
    assert len(calls) == 1
    setup.ensure_model("other")
    assert json.loads(calls[-1].data)["model"] == "other"
    with pytest.raises(RuntimeError, match="stopped"):
        setup.ensure_model("incomplete")
