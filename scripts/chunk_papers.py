"""Chunk parsed academic paper JSONs (from parse_pdfs.py v2) into RAG chunks.

Uses the `sections` produced by the parser (kind / path / pages) instead of
re-detecting headings from raw text. Each chunk:
  * stays inside ONE section (never crosses a heading)
  * carries section kind, heading path, page, paper metadata
  * keeps tables as their own chunks (header row repeated if a table is split)
  * has `embedding_text` = title + section path + text (better retrieval)
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ALLOWED_SECTIONS = {"abstract", "methods", "results", "limitations", "research_gap"}
EXTRA_SECTIONS = {"introduction", "related_work"}  # added by --include-intro
ALWAYS_EXCLUDED = {"references", "acknowledgments", "appendix", "front_matter"}

TABLE_RE = re.compile(r"\[TABLE\]\n(.*?)\n\[/TABLE\]", re.S)

# a section whose HEADING looks like a bibliography is dropped even if the parser mislabelled it
BIBLIO_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s*|[IVX]+\.?\s+)?(?:references?|bibliograph\w*|bibliograf\w*|"
    r"refer[e\u00ea]ncias?|referencias|daftar pustaka|literature cited|works cited|"
    r"\u0441\u043f\u0438\u0441\u043e\u043a \u043b\u0438\u0442\u0435\u0440\u0430\u0442\u0443\u0440\u044b|\u0431\u0438\u0431\u043b\u0438\u043e\u0433\u0440\u0430\u0444\u0438\u044f)\b",
    re.I,
)

# lines that betray author / affiliation / journal front matter (not an abstract)
FRONT_NOISE_RE = re.compile(
    r"@|\buniversit|\bdepartment\b|\binstitut|\borcid\b|\bcorresponding\b|\breceived\b|"
    r"\baccepted\b|\bdoi\b|\u00a9|\bissn\b|\bvol\.|\bcopyright\b",
    re.I,
)
ABSTRACT_LEAD_RE = re.compile(
    r"^(?:abstract|resumen|resumo|abstrak|r[e\u00e9]sum[e\u00e9]|\u0430\u043d\u043d\u043e\u0442\u0430\u0446\u0438\u044f)\s*[:.\u2014\u2013-]*\s*",
    re.I,
)
KEYWORDS_CUT_RE = re.compile(r"\b(?:key\s*words?|palabras clave|palavras-chave|kata kunci|index terms)\s*[:.\u2014\u2013-]", re.I)

# cue words -> chunk-level signals (work even when the paper has no Limitations heading)
LIMIT_RE = re.compile(
    r"\blimitations?\b|\bshortcomings?\b|\bdrawbacks?\b|\bweakness(?:es)?\b|\bcaveats?\b|"
    r"small sample|constrained by|cannot be generali[sz]ed|not generali[sz]able|"
    r"limited generali[sz]ability|\blimited by\b",
    re.I,
)
FUTURE_RE = re.compile(
    r"future (?:work|research|stud(?:y|ies)|directions?|investigations?)|"
    r"further (?:research|stud(?:y|ies)|investigation|work)",
    re.I,
)
FINDINGS_RE = re.compile(
    r"\b(?:we (?:show|demonstrate|find|found|observe) that|"
    r"results (?:show|demonstrate|indicate|suggest|reveal)|outperform(?:s|ed|ing)?|"
    r"achiev(?:es|ed|ing) [^.\n]{0,60}?\d)",
    re.I,
)
METHODS_RE = re.compile(
    r"\b(?:we (?:train|trained|evaluate|evaluated|implement|implemented|propose|proposed|use|used) "
    r"(?:a|an|the)?\s*(?:model|method|framework|algorithm|architecture|dataset|pipeline)|"
    r"proposed (?:model|method|framework|approach|architecture|system)|"
    r"experimental setup|hyperparameters?|training details?|loss function|cross-validation)\b",
    re.I,
)
MIN_CHUNK_CHARS = 40
MIXED_FINDINGS_RE = re.compile(r"\b(?:findings|results)\b", re.I)
GAP_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*(?:(?:\d+[.)]|[•●])[^\S\n]*)?"
    r"(?:research|knowledge|literature|evidence)\s+gaps?"
    r"(?:\s+identified\b|[^\S\n]*:|[^\S\n]*$)\s*",
    re.I,
)
DISCUSSION_FINDINGS_RE = re.compile(
    r"\b(?:results|findings)\s+(?:show|demonstrate|indicate|suggest|reveal|prove)\b", re.I
)
GAP_HEADING_RE = re.compile(
    r"\b(?:research|knowledge|literature|evidence)\s+gaps?\b|^gaps?$", re.I
)
GAP_RE = re.compile(
    r"\b(?:research gaps?|knowledge gaps?|gaps? in the (?:literature|research|evidence)|"
    r"(?:little|limited|few|no|a lack of) (?:prior )?(?:research|evidence|studies)|"
    r"(?:has|have) (?:received little attention|not (?:yet )?been (?:studied|explored|investigated))|"
    r"remains? (?:largely )?(?:unexplored|underexplored|understudied))\b",
    re.I,
)


# --------------------------------------------------------------------------- #
# Splitting helpers
# --------------------------------------------------------------------------- #

def hard_split(text: str, max_chars: int) -> list[str]:
    """Split a very long sentence on word boundaries (never drops text)."""
    parts, buf = [], ""
    for word in text.split():
        nxt = f"{buf} {word}" if buf else word
        if len(nxt) <= max_chars:
            buf = nxt
        else:
            if buf:
                parts.append(buf)
            while len(word) > max_chars:
                parts.append(word[:max_chars])
                word = word[max_chars:]
            buf = word
    if buf:
        parts.append(buf)
    return parts


def split_long_paragraph(para: str, max_chars: int) -> list[str]:
    """Return pieces <= max_chars, cutting on sentence boundaries when possible."""
    if len(para) <= max_chars:
        return [para]
    pieces, buf = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", para):
        if len(sent) > max_chars:
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.extend(hard_split(sent, max_chars))
            continue
        nxt = f"{buf} {sent}" if buf else sent
        if len(nxt) <= max_chars:
            buf = nxt
        else:
            pieces.append(buf)
            buf = sent
    if buf:
        pieces.append(buf)
    return pieces


def overlap_tail(chunk: str, overlap_chars: int) -> str:
    """Last ~overlap_chars of a chunk, starting at a sentence (or at least word) boundary."""
    if overlap_chars <= 0 or len(chunk) <= overlap_chars:
        return ""
    tail = chunk[-overlap_chars:]
    m = re.search(r"(?<=[.!?])\s+", tail)
    if m:
        return tail[m.end():].strip()
    return tail[tail.find(" ") + 1:].strip() if " " in tail else ""


def split_into_chunks(text: str, max_chars: int = 1200, overlap_chars: int = 150) -> list[str]:
    """Pack paragraphs into overlapping chunks <= max_chars."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    units: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if para:
            units.extend(split_long_paragraph(para, max_chars))

    chunks: list[str] = []
    cur = ""
    for unit in units:
        cand = f"{cur}\n\n{unit}" if cur else unit
        if len(cand) <= max_chars:
            cur = cand
            continue
        chunks.append(cur)
        tail = overlap_tail(cur, overlap_chars)
        cur = f"{tail}\n\n{unit}" if tail and len(tail) + 2 + len(unit) <= max_chars else unit
    if cur:
        chunks.append(cur)
    return chunks


def split_table(markdown: str, max_chars: int) -> list[str]:
    """Keep a table in one chunk; if too big, split by rows and repeat the header."""
    if len(markdown) <= max_chars:
        return [markdown]
    lines = markdown.splitlines()
    header, rows = lines[:2], lines[2:]
    out, cur = [], list(header)
    for row in rows:
        if len("\n".join(cur + [row])) > max_chars and len(cur) > len(header):
            out.append("\n".join(cur))
            cur = list(header)
        cur.append(row)
    if len(cur) > len(header):
        out.append("\n".join(cur))
    return out or [markdown]


def split_segments(text: str) -> list[tuple[str, str]]:
    """Section text -> [("text", ...), ("table", ...), ...] in order."""
    segs, pos = [], 0
    for m in TABLE_RE.finditer(text):
        before = text[pos:m.start()].strip()
        if before:
            segs.append(("text", before))
        segs.append(("table", m.group(1).strip()))
        pos = m.end()
    rest = text[pos:].strip()
    if rest:
        segs.append(("text", rest))
    return segs


# --------------------------------------------------------------------------- #
# Page lookup
# --------------------------------------------------------------------------- #

def collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def locate_page(piece: str, page_texts: dict[int, str], p0: int, p1: int) -> int:
    """Page where the chunk starts (found by matching its first ~60 chars)."""
    key = collapse(piece)[:60]
    if key:
        for pg in range(p0, max(p0, p1) + 1):
            if key in page_texts.get(pg, ""):
                return pg
    return p0


# --------------------------------------------------------------------------- #
# Abstract inference + signals
# --------------------------------------------------------------------------- #

def infer_abstract(sections: list[dict], max_chars: int = 2500) -> tuple[str, dict] | None:
    """No 'abstract' heading found: take the first long paragraph of the front part
    (before the first recognised body section), skipping authors/affiliations."""
    front = []
    for sec in sections:
        if sec.get("kind") not in {"front_matter", "other"} or sec.get("page_start", 1) > 2:
            break
        front.append(sec)
    for sec in front:
        for seg_type, seg in split_segments(sec.get("text", "")):
            if seg_type != "text":
                continue
            for para in (p.strip() for p in seg.split("\n\n")):
                para = ABSTRACT_LEAD_RE.sub("", para).strip()
                para = KEYWORDS_CUT_RE.split(para)[0].strip()
                if len(para) >= 300 and not FRONT_NOISE_RE.search(para[:400]):
                    return para[:max_chars], sec
    return None


def chunk_signals(section: str, text: str, chunk_type: str = "text") -> list[str]:
    sig = []
    if section == "limitations" or (
        section not in {"introduction", "related_work"} and LIMIT_RE.search(text)
    ):
        sig.append("limitations")
    if section == "future_work" or FUTURE_RE.search(text):
        sig.append("future_work")
    if section != "related_work" and (
        FINDINGS_RE.search(text) or (chunk_type == "table" and section in {"results", "discussion"})
    ):
        sig.append("key_findings")
    if section in {"other", "unclassified"} and METHODS_RE.search(text):
        sig.append("methods")
    return sig


# --------------------------------------------------------------------------- #
# Paper -> chunks
# --------------------------------------------------------------------------- #

def chunk_paper_record(
    record: dict,
    allowed_sections: set[str],
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[dict]:
    sections = record.get("sections")
    if not sections:
        return []

    source_id = record.get("source_id", "")
    title = record.get("title", "")
    page_texts = {p.get("page", 0): collapse(p.get("text") or "") for p in record.get("pages") or []}

    def make(piece, chunk_type, label, path, p0, p1, extra=None):
        context = f"{title}\n[{label}] {path}".strip() if path else f"{title}\n[{label}]".strip()
        row = {
            "chunk_id": "",
            "source_id": source_id,
            "source_name": record.get("source_name", ""),
            "source_url": record.get("source_url", ""),
            "title": title,
            "publication_year": record.get("publication_year", ""),
            "doi": record.get("doi", ""),
            "page": locate_page(piece, page_texts, p0, p1),
            "page_start": p0,
            "page_end": p1,
            "section": label,
            "section_path": path,
            "chunk_type": chunk_type,
            "word_count": len(piece.split()),
            "signals": chunk_signals(label, piece, chunk_type),
            "text": piece,
            "embedding_text": f"{context}\n{piece}",
        }
        if extra:
            row.update(extra)
        return row

    # drop bibliography-like sections whatever the parser called them
    usable_all = [s for s in sections if not BIBLIO_RE.match((s.get("heading") or "").strip())]

    def add_section_chunks(chunks, kind, text, sec, path, p0, p1):
        for segment_type, segment in split_segments(text):
            if kind in allowed_sections:
                if segment_type == "table":
                    pieces = split_table(segment, max_chars * 2)
                else:
                    pieces = split_into_chunks(segment, max_chars, overlap_chars)
                for piece in pieces:
                    if piece:
                        chunks.append(make(piece, segment_type, kind, path, p0, p1,
                                           {"abstract_inferred": True}
                                           if kind == "abstract" and sec.get("kind_inferred") else None))

            if segment_type != "text":
                continue
            cues = [("research_gap", GAP_RE), ("limitations", LIMIT_RE)]
            if kind == "discussion":
                cues.append(("results", DISCUSSION_FINDINGS_RE))
            for label, cue in cues:
                if label not in allowed_sections or label == kind:
                    continue
                if label == "limitations" and kind not in {"discussion", "conclusion", "other"}:
                    continue
                for passage in re.split(r"(?<=[.!?])\s+|\n{2,}", segment):
                    passage = passage.strip()
                    if len(passage) < MIN_CHUNK_CHARS or not cue.search(passage):
                        continue
                    for piece in split_into_chunks(passage, max_chars, overlap_chars):
                        chunks.append(make(piece, "text", label, path, p0, p1,
                                           {"section_inferred": True}))

    chunks = []
    for sec in usable_all:
        kind = sec.get("kind", "other")
        if kind in ALWAYS_EXCLUDED:
            continue
        heading = sec.get("heading") or ""
        path = sec.get("path") or heading
        p0, p1 = sec.get("page_start", 1), sec.get("page_end", 1)
        text = sec.get("text", "")
        if kind == "abstract":
            text = KEYWORDS_CUT_RE.split(text, maxsplit=1)[0].strip()

        blocks = [(kind, text)]
        if GAP_HEADING_RE.search(heading):
            if MIXED_FINDINGS_RE.search(heading):
                marker = GAP_BLOCK_RE.search(text)
                blocks = [("results", text)]
                if marker:
                    blocks = [("results", text[:marker.start()]),
                              ("research_gap", text[marker.end():])]
            else:
                blocks = [("research_gap", text)]

        for kind, text in blocks:
            add_section_chunks(chunks, kind, text, sec, path, p0, p1)

    # papers with no 'abstract' heading: infer it from the front part of the paper
    if "abstract" in allowed_sections and not any(s.get("kind") == "abstract" for s in sections):
        found = infer_abstract(usable_all)
        if found:
            text, sec = found
            p0, p1 = sec.get("page_start", 1), sec.get("page_end", 1)
            inferred = [make(piece, "text", "abstract", "Abstract (inferred)", p0, p1,
                             {"abstract_inferred": True})
                        for piece in split_into_chunks(text, max_chars, overlap_chars)]
            chunks = inferred + chunks

    for i, ch in enumerate(chunks):
        ch["chunk_id"] = f"{source_id}::c{i:04d}"
        ch.setdefault("abstract_inferred", False)
    return chunks


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                             suffix=".tmp", delete=False)
    staging = Path(out.name)
    try:
        with out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        staging.replace(path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parsed-dir", type=Path, default=ROOT / "data" / "parsed",
                        help="Directory containing parsed JSON files")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "chunks" / "chunks.jsonl",
                        help="Output JSONL path for chunks")
    parser.add_argument("--max-chars", type=int, default=1200,
                        help="Maximum characters per chunk (default: 1200 ~ 300 tokens)")
    parser.add_argument("--overlap-chars", type=int, default=150,
                        help="Overlap characters between consecutive chunks (default: 150)")
    parser.add_argument("--sections", type=str, default=None,
                        help="Comma-separated section kinds to keep "
                             f"(default: {','.join(sorted(DEFAULT_ALLOWED_SECTIONS))})")
    parser.add_argument("--include-intro", "--include-other", action="store_true",
                        dest="include_intro",
                        help="Also keep introduction and related_work sections")
    parser.add_argument("--include-needs-ocr", action="store_true",
                        help="Include papers with status=='needs_ocr' (skipped by default)")
    args = parser.parse_args()
    if args.max_chars <= 0 or args.overlap_chars < 0:
        parser.error("--max-chars must be positive and --overlap-chars must be non-negative")

    if not args.parsed_dir.exists():
        parser.error(f"Parsed directory not found: {args.parsed_dir}")

    if args.sections:
        allowed = {s.strip() for s in args.sections.split(",") if s.strip()}
    else:
        allowed = set(DEFAULT_ALLOWED_SECTIONS)
    if args.include_intro:
        allowed |= EXTRA_SECTIONS

    parsed_files = sorted(f for f in args.parsed_dir.glob("*.json"))
    if not parsed_files:
        parser.exit(1, f"No parsed JSON files found under {args.parsed_dir}\n")

    all_chunks: list[dict] = []
    papers_with_chunks = 0
    old_format = 0
    skipped_ocr = 0
    by_section: Counter = Counter()
    missing_sections: Counter = Counter()
    with_abstract = inferred_abstract = 0

    for json_path in parsed_files:
        try:
            record = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as error:
            print(f"{json_path.name}: {error}", file=sys.stderr)
            continue
        if not args.include_needs_ocr and record.get("status") == "needs_ocr":
            skipped_ocr += 1
            continue
        if not record.get("sections"):
            old_format += 1
            continue

        paper_chunks = chunk_paper_record(record, allowed, args.max_chars, args.overlap_chars)
        missing_sections.update(allowed - {chunk["section"] for chunk in paper_chunks})
        if paper_chunks:
            papers_with_chunks += 1
            has_abs = any(x["section"] == "abstract" for x in paper_chunks)
            with_abstract += has_abs
            inferred_abstract += has_abs and any(x["abstract_inferred"] for x in paper_chunks)
            all_chunks.extend(paper_chunks)
            by_section.update(c["section"] for c in paper_chunks)

    write_jsonl(args.output, all_chunks)
    print(f"Wrote {len(all_chunks)} chunks from {papers_with_chunks}/{len(parsed_files)} papers to {args.output}")
    if skipped_ocr:
        print(f"skipped {skipped_ocr} papers with status=='needs_ocr' (pass --include-needs-ocr to keep)")
    if old_format:
        print(f"WARNING: {old_format} files have no 'sections' (parsed with the old parser) -> re-run parse_pdfs.py")
    if papers_with_chunks:
        print(f"sections missing from processed papers: {dict(sorted(missing_sections.items()))}")
        print(f"papers with an abstract chunk: {with_abstract}/{papers_with_chunks} "
              f"(inferred for {inferred_abstract})")
        sig = Counter(s for ch in all_chunks for s in ch["signals"])
        print(f"chunks with signals: {dict(sig)}")
    if all_chunks:
        avg = sum(len(c["text"]) for c in all_chunks) / len(all_chunks)
        print(f"avg chunk length: {avg:.0f} chars | by section: {dict(by_section.most_common())}")


if __name__ == "__main__":
    sys.exit(main())
