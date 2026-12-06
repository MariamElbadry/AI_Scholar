"""Parse local research-paper PDFs into clean, structured JSON records.

Uses PyMuPDF (text, fonts, layout) + pdfplumber (tables).

What it fixes compared to plain get_text():
  * two-column layouts   -> blocks are re-ordered column by column
  * tables               -> extracted with pdfplumber, written as markdown, and
                            their cells are removed from the body text (no duplication)
  * running headers/footers, page numbers, arXiv-style rotated stamps -> removed
  * hyphenation / ligatures / soft hyphens / glued words -> normalised
  * paragraphs split across columns or pages -> merged back
  * headings (font size / bold / known names) -> sections with a `kind`
    (abstract, introduction, methods, results, limitations, future_work,
    conclusion, references, ...) so the chunker can work per section
  * quality flags per page / document (needs_ocr, garbled math, warnings)

v2.6 changes:
  * Evaluation / Ablation headings -> results; setup / dataset headings -> methods
  * custom-named method sections inferred by position (kind_inferred = true)
  * limitations of *other* work in intro / related work are no longer flagged
  * key_findings only matches result statements
  * abstract found by fallback becomes a real section; per-paper `coverage`

v2.5 changes:
  * automatic publication_year fallback from publication_date or arXiv URLs
  * extra section signals (key_findings alongside limitation & future_work)
  * per-section word_count & has_table metadata for downstream chunking
  * --show-sections flag to inspect detected sections per file during runs
  * safer section-kind inheritance, admin/meta filtering & has_limitation_cue

Install:  python -m pip install pymupdf pdfplumber
"""

import argparse
import csv
import json
import logging
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
PARSER_VERSION = "2.8"

# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #

LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    "\ufb05": "st", "\ufb06": "st",
}
LIG_RE = re.compile("|".join(map(re.escape, LIGATURES)))
INVISIBLE_RE = re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
SPACED_LETTERS_RE = re.compile(r"\b(?:[A-Za-z]\s){3,}[A-Za-z]\b")


def normalize_text(text: str) -> str:
    """Ligatures, invisible chars, nbsp, repeated spaces (keeps math symbols intact)."""
    if not text:
        return ""
    text = LIG_RE.sub(lambda m: LIGATURES[m.group(0)], text)
    text = INVISIBLE_RE.sub("", text)
    text = text.replace("\xa0", " ").replace("\u2009", " ").replace("\u202f", " ")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    return text.strip()


def clean_extracted_text(text: str) -> str:
    """Normalise whitespace and line breaks (used for fallback page text)."""
    if not text:
        return ""
    lines = [normalize_text(line) for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"([a-z])-\n([a-z])", r"\1\2", cleaned)  # de-hyphenate
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def join_lines(lines: list[str]) -> str:
    """Join the lines of one block into a paragraph (fixes end-of-line hyphenation)."""
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and line[:1].islower():
            out = out[:-1] + line
        else:
            out += " " + line
    return out


def glued_ratio(text: str) -> float:
    """Share of very long letter-only tokens -> sign of words glued together."""
    words = text.split()
    if len(text) < 300 or not words:
        return 0.0
    long_tokens = re.findall(r"[A-Za-z]{25,}", text)
    return len(long_tokens) / len(words)


def count_quality_chars(text: str) -> tuple[int, int]:
    """(math-ish chars, garbled chars). Garbled = private-use area / replacement char."""
    math_chars = garbled = 0
    for ch in text:
        o = ord(ch)
        if 0xE000 <= o <= 0xF8FF or o == 0xFFFD:
            garbled += 1
        elif 0x0370 <= o <= 0x03FF or 0x2190 <= o <= 0x22FF or 0x27C0 <= o <= 0x27EF:
            math_chars += 1
    return math_chars, garbled


# --------------------------------------------------------------------------- #
# Metadata lookups & year inference
# --------------------------------------------------------------------------- #

def id_keys(value) -> set[str]:
    """All reasonable spellings of an id (openalex:W123, https://openalex.org/W123, W123, doi...)."""
    s = str(value).strip().lower()
    if not s:
        return set()
    keys = {s}
    s2 = s.rstrip("/")
    keys.add(s2.rsplit("/", 1)[-1])
    if ":" in s and not s.startswith("http"):
        keys.add(s.split(":", 1)[1])
    m = re.search(r"\bw\d+\b", s)
    if m:
        keys.add(m.group(0))
        keys.add("openalex:" + m.group(0))
    if "doi.org/" in s:
        keys.add(s.split("doi.org/", 1)[1])
    return keys


def infer_publication_year(pub_year, pub_date: str = "", url: str = "") -> str:
    """Return publication_year if present; otherwise infer from publication_date or arXiv URL."""
    if pub_year not in (None, "", []):
        s_year = str(pub_year).strip()
        m_yr = re.search(r"\b(?:19|20)\d{2}\b", s_year)
        if m_yr:
            return m_yr.group(0)
        if s_year:
            return s_year

    m_date = re.search(r"\b(?:19|20)\d{2}\b", str(pub_date or ""))
    if m_date:
        return m_date.group(0)

    m_arx = re.search(r"arxiv\.org/(?:pdf|abs)/(\d{2})\d{2}\.\d+", str(url or ""), flags=re.I)
    if m_arx:
        yy = int(m_arx.group(1))
        return str(2000 + yy if yy < 90 else 1900 + yy)

    return ""


def load_candidates_lookup(candidates_path: Path | None) -> dict[str, dict]:
    """Map paper_id / sha256 / doi -> title, publication_year, doi from candidates.jsonl."""
    lookup: dict[str, dict] = {}
    if not candidates_path or not candidates_path.exists():
        return lookup

    with candidates_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            info = {
                "title": rec.get("title") or rec.get("display_name") or "",
                "publication_year": rec.get("publication_year") or rec.get("year") or "",
                "publication_date": rec.get("publication_date") or "",
                "doi": rec.get("doi") or "",
            }
            for key_field in ("paper_id", "id", "openalex_id", "doi", "sha256", "pdf_sha256"):
                val = rec.get(key_field)
                if val:
                    for k in id_keys(val):
                        lookup[k] = info
    return lookup


def load_state_lookup(state_root: Path | None) -> dict[str, dict]:
    """Scan all state JSON files (across all batches) and map pdf hash -> metadata."""
    lookup: dict[str, dict] = {}
    if not state_root or not state_root.exists():
        return lookup

    for json_path in state_root.rglob("*.json"):
        if state_root.name.lower() != "state" and "state" not in [p.lower() for p in json_path.parts]:
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue

        meta = {
            "paper_id": data.get("paper_id") or json_path.stem,
            "source_url": data.get("final_url") or data.get("url") or "",
        }

        keys = set()
        if json_path.stem:
            keys.add(json_path.stem.lower())
        if data.get("sha256"):
            keys.add(str(data["sha256"]).lower())
        if data.get("relative_path"):
            keys.add(Path(str(data["relative_path"])).stem.lower())

        for key in keys:
            lookup[key] = meta

    return lookup


# --------------------------------------------------------------------------- #
# Layout: blocks, columns, headers/footers
# --------------------------------------------------------------------------- #

PAGE_NUM_RE = re.compile(r"^(page\s+)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.I)


def _is_bold_line(li: dict) -> bool:
    """A line that is (almost) entirely bold. Mixed lines count as normal text."""
    return li["bold"] >= 0.8


def _mark_heading_lines(infos: list[dict]) -> None:
    """Flag lines that ARE a heading by their text alone (known section name, or a
    short ALL-CAPS line), whatever their font. Only at the start of a block or right
    after a sentence end, so a wrapped word like "Results" inside a paragraph is safe."""
    for i, li in enumerate(infos):
        t = li["text"].strip()
        ok = False
        if len(t) <= 60 and (i == 0 or re.search(r"[.!?:;]$", infos[i - 1]["text"].strip())):
            if KNOWN_HEADING_RE.match(t) or RESEARCH_GAP_HEADING_RE.match(t):
                ok = True
            elif (t.isupper() and 2 <= len(t.split()) <= 8 and sum(c.isalpha() for c in t) >= 6
                  and not any(c.isdigit() for c in t)):
                ok = True
        li["_hl"] = ok


def split_block_lines(infos: list[dict]) -> list[list[dict]]:
    """PyMuPDF often glues a heading line and the paragraph after it into ONE block.

    If a block contains a short bold (or clearly bigger) line group next to normal
    text, split it at every style change so the heading becomes its own block.
    """
    if len(infos) < 2:
        return [infos]
    _mark_heading_lines(infos)
    groups = [[infos[0]]]
    for li in infos[1:]:
        prev = groups[-1][-1]
        flip = (li["_hl"] != prev["_hl"] or _is_bold_line(li) != _is_bold_line(prev)
                or abs(li["size"] - prev["size"]) >= 1.0)
        if flip:
            groups.append([li])
        else:
            groups[-1].append(li)
    if len(groups) == 1:
        return groups

    def short(g):
        return len(g) <= 2 and sum(len(l["text"]) for l in g) <= 120

    def gsize(g):
        return sum(l["size_w"] for l in g) / max(sum(l["chars"] for l in g), 1)

    heading_like = False
    for i, g in enumerate(groups):
        if not short(g):
            continue
        if all(l["_hl"] for l in g):
            heading_like = True
            continue
        others = [gsize(o) for j, o in enumerate(groups) if j != i]
        if _is_bold_line(g[0]) and any(not _is_bold_line(o[0])
                                       for j, o in enumerate(groups) if j != i):
            heading_like = True
        elif gsize(g) >= max(others) + 1.0:
            heading_like = True
    return groups if heading_like else [infos]


def _make_block(group: list[dict]) -> dict | None:
    chars = sum(l["chars"] for l in group)
    if not chars:
        return None
    lines = [l["text"] for l in group]
    text = normalize_text(join_lines(lines))
    if len(lines) == 1 and len(text) <= 60:
        text = SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), text)
    if not text:
        return None
    x0 = min(l["bbox"][0] for l in group)
    y0 = min(l["bbox"][1] for l in group)
    x1 = max(l["bbox"][2] for l in group)
    y1 = max(l["bbox"][3] for l in group)
    return {
        "kind": "text",
        "bbox": (x0, y0, x1, y1),
        "lines": lines,
        "text": text,
        "size": sum(l["size_w"] for l in group) / chars,
        "bold": sum(l["bold_chars"] for l in group) / chars,
        "chars": chars,
        "heading_level": 0,
    }


def extract_page_blocks(page) -> list[dict]:
    """Text blocks with bbox, font size and boldness (rotated text is skipped)."""
    data = page.get_text("dict")
    out = []
    for b in data.get("blocks", []):
        if b.get("type") != 0:
            continue
        infos = []
        for ln in b.get("lines", []):
            _, dy = ln.get("dir", (1, 0))
            if abs(dy) > 0.5:  # rotated: arXiv stamps, watermarks, side captions
                continue
            parts, size_w, chars, bold_chars = [], 0.0, 0, 0
            for sp in ln.get("spans", []):
                t = sp.get("text", "")
                n = len(t.strip())
                if n:
                    size_w += sp.get("size", 0) * n
                    chars += n
                    if (sp.get("flags", 0) & 16) or "bold" in sp.get("font", "").lower():
                        bold_chars += n
                parts.append(t)
            txt = "".join(parts).strip()
            if txt and chars:
                bbox = tuple(ln.get("bbox", b["bbox"]))
                size = size_w / chars
                m = RUNIN_RE.match(txt)
                if m and any(c.islower() for c in m.group(1)):
                    m = None
                m = m or (ABSTRACT_RUNIN_RE.match(txt) if page.number < 3 else None)
                if m:
                    kw = m.group(1).strip()
                    kw_chars = len(kw.replace(" ", ""))
                    rest = txt[m.end():].strip()
                    rest_chars = chars - kw_chars
                    if rest and rest_chars >= 10:
                        infos.append({"text": kw, "chars": kw_chars, "size_w": size * kw_chars,
                                      "size": size, "bold_chars": kw_chars, "bold": 1.0,
                                      "bbox": bbox})
                        infos.append({"text": rest, "chars": rest_chars,
                                      "size_w": size * rest_chars, "size": size,
                                      "bold_chars": 0, "bold": 0.0, "bbox": bbox})
                        continue
                infos.append({
                    "text": txt, "chars": chars, "size_w": size_w,
                    "size": size, "bold_chars": bold_chars,
                    "bold": bold_chars / chars,
                    "bbox": bbox,
                })
        for group in split_block_lines(infos):
            blk = _make_block(group)
            if blk:
                out.append(blk)
    return out


def margin_key(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower())[:80]


def in_margin(bbox, page_h: float, frac: float = 0.07) -> bool:
    return bbox[3] < frac * page_h or bbox[1] > (1 - frac) * page_h


def find_margin_noise(raw_pages: list[dict]) -> set[str]:
    """Texts that repeat in the top/bottom margin of many pages (running headers/footers)."""
    n = len(raw_pages)
    if n < 4:
        return set()
    counter: Counter = Counter()
    for p in raw_pages:
        seen = {margin_key(b["text"]) for b in p["blocks"] if in_margin(b["bbox"], p["h"], 0.15)}
        counter.update(seen)
    threshold = max(3, int(0.3 * n))
    return {k for k, c in counter.items() if c >= threshold}


FOOTNOTE_RE = re.compile(
    r"^(?:[\u2217*\u2020\u2021\u00a7]\s?\w|Manuscript received|Corresponding author|Equal contribution)", re.I)


def is_noise(block: dict, page_h: float, noise_keys: set[str]) -> bool:
    if not in_margin(block["bbox"], page_h, 0.15):
        return False
    text = block["text"]
    return (bool(PAGE_NUM_RE.match(text)) or bool(FOOTNOTE_RE.match(text))
            or margin_key(text) in noise_keys)


def spans_center(bbox, page_w: float) -> bool:
    x0, _, x1, _ = bbox
    mid = page_w / 2
    return (x1 - x0) > 0.6 * page_w or (x0 < mid - 0.04 * page_w and x1 > mid + 0.04 * page_w)


def order_blocks(blocks: list[dict], page_w: float) -> list[dict]:
    """Reading order for 1- and 2-column pages.

    Full-width blocks (title, abstract, wide tables/figures) split the page into
    zones; inside a zone the left column is read first, then the right one.
    """
    key = lambda b: (b["bbox"][1], b["bbox"][0])  # noqa: E731
    ordered, left, right = [], [], []

    def flush():
        ordered.extend(sorted(left, key=key))
        ordered.extend(sorted(right, key=key))
        left.clear()
        right.clear()

    for b in sorted(blocks, key=key):
        if spans_center(b["bbox"], page_w):
            flush()
            ordered.append(b)
        elif (b["bbox"][0] + b["bbox"][2]) / 2 < page_w / 2:
            left.append(b)
        else:
            right.append(b)
    flush()
    return ordered


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def clean_cell(cell) -> str:
    if cell is None:
        return ""
    return normalize_text(str(cell).replace("\n", " "))


def rows_to_markdown(rows: list[list[str]]) -> str:
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    esc = lambda c: c.replace("|", "\\|")  # noqa: E731
    lines = ["| " + " | ".join(esc(c) for c in rows[0]) + " |",
             "| " + " | ".join("---" for _ in range(width)) + " |"]
    for r in rows[1:]:
        lines.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(lines)


def missing_labels(rows: list[list[str]]) -> bool:
    """First column holds only numbers AND looks like metric values (decimals / %) or the
    header cell is empty -> the method-name column was lost. A plain 1,2,3 index column is OK."""
    if len(rows) < 3 or max(len(r) for r in rows) < 3:
        return False
    first = [r[0] for r in rows[1:] if r and r[0]]
    if len(first) < 2 or len(first) < 0.8 * (len(rows) - 1):
        return False
    if not all(re.fullmatch(r"[\d.,%/\s\u2013\u2212\u00b1-]+", c) for c in first):
        return False
    has_metric = any(re.search(r"\d[.,]\d|%", c) for c in first)
    return has_metric or not rows[0][0].strip()


def table_text(rows: list[list[str]]) -> str:
    note = "(incomplete table: row labels may be missing)\n" if missing_labels(rows) else ""
    return note + rows_to_markdown(rows)


def extract_tables(plumber_page, page_w: float, page_h: float) -> list[dict]:
    """Ruled tables found by pdfplumber, filtered to avoid false positives."""
    tables = []
    try:
        found = plumber_page.find_tables()
    except Exception:
        return tables
    for t in found:
        try:
            raw_rows = t.extract()
        except Exception:
            continue
        rows = [[clean_cell(c) for c in r] for r in (raw_rows or []) if r]
        rows = [r for r in rows if any(r)]
        if len(rows) < 3 or max(len(r) for r in rows) < 2:
            continue
        cells = sum(len(r) for r in rows)
        filled = sum(1 for r in rows for c in r if c)
        if filled / cells < 0.3:
            continue
        # Reject bordered prose boxes where almost every row has only 1 non-empty cell
        single_cell_rows = sum(1 for r in rows if sum(1 for c in r if c) <= 1)
        if single_cell_rows / len(rows) >= 0.7:
            continue
        x0, y0, x1, y1 = t.bbox
        if (x1 - x0) * (y1 - y0) > 0.6 * page_w * page_h:
            continue
        lens = [len(c) for r in rows for c in r if c]
        if lens and sum(lens) / len(lens) > 200:
            continue
        tables.append({"bbox": (x0, y0, x1, y1), "rows": rows})
    return tables


def overlap_ratio(inner, outer) -> float:
    """Share of `inner` bbox area that lies inside `outer`."""
    ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    area = max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-6)
    return (ix1 - ix0) * (iy1 - iy0) / area


# --------------------------------------------------------------------------- #
# Headings / sections
# --------------------------------------------------------------------------- #

_HEADING_NAMES = (
    r"abstract|introduction|related work|literature review|background|preliminaries|"
    r"materials? and methods?|methods?|methodology|experiments?|results?(?: and discussion)?|"
    r"discussion|limitations?(?: and future (?:work|directions))?|future (?:work|directions)|"
    r"recommendations?|conclusions?(?: and (?:recommendations?|future (?:work|directions)))?|"
    r"references|bibliography|acknowledg(?:e)?ments?|appendix|"
    # Spanish / Portuguese / French / Indonesian / Russian
    r"resumen|resumo|abstrak|r[\u00e9e]sum[\u00e9e]|introducci[\u00f3o]n|introdu[\u00e7c][\u00e3a]o|"
    r"metodolog[\u00eda]a|metodologia|m[\u00e9e]todos?|resultados?|r[\u00e9e]sultats?|"
    r"discusi[\u00f3o]n|discuss[\u00e3a]o|conclusi[\u00f3o]n(?:es)?|conclus[\u00f5o]es|"
    r"referencias|refer[\u00eae]ncias|bibliograf[\u00eda]a|pendahuluan|metode|hasil|pembahasan|"
    r"kesimpulan|daftar pustaka|keterbatasan|limitaciones|limita[\u00e7c][\u00f5o]es|"
    r"agradecimientos|agradecimentos|"
    r"аннотация|введение|методы|методология|результаты|обсуждение|заключение|выводы|"
    r"ограничения|список литературы|литература|благодарности"
)
RESEARCH_GAP_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*(?:[.)]\s*|\s+))?"
    r"(?:(?:research|knowledge|literature|evidence)\s+)?gaps?\s*:?$", re.I
)
KNOWN_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVX]+|[A-Z])[.)]?\s+)?"
    r"(?:" + _HEADING_NAMES + r"|appendix.*|supplementary.*)\s*:?$",
    re.I,
)
RUNIN_RE = re.compile(
    r"^((?:\d+(?:\.\d+)*[.)]?\s+)?(?:" + _HEADING_NAMES + r"))\s*[:.\u2014\u2013-]?\s+(?=\S)",
    re.I,
)
ABSTRACT_RUNIN_RE = re.compile(
    r"^((?:A[Bb][Ss][Tt][Rr][Aa][Cc][Tt]|Resumen|Resumo|Abstrak|Аннотация))(?:\s*[:\u2014\u2013]\s*|\.\s+|\s+-\s+)(?=\S)")
REFERENCES_RE = re.compile(
    r"^(?:references?(?: list| cited| and notes)?|bibliography|works cited|literature cited|"
    r"referencias(?: bibliogr\S+)?|refer\u00eancias(?: bibliogr\S+)?|r\u00e9f\u00e9rences(?: bibliogr\S+)?|"
    r"bibliograf\S+|daftar (?:pustaka|referensi)|список литературы|библиография)\s*:?$")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,2})\.?\s+[A-Z][^\n]{2,100}$")
NOT_HEADING_RE = re.compile(
    r"(https?://|www\.|@|\bissn\b|\bisbn\b|\bdoi\b|\bvol\.|\bissue\b|\u00a9|"
    r"^(dr|prof|mr|mrs|ms)\.?\s|\buniversity\b|\binstitute\b|\bdepartment\b)", re.I)
CAPTION_RE = re.compile(
    r"^(fig(ure)?|table|algorithm|eq(uation)?)\b\.?\s*(\d|[ivxlc]+\b|[a-z]\d)", re.I)

ADMIN_OR_META_RE = re.compile(
    r"\b(acknowledg\w*|agradec\w*|appendix|appendices|anexo\w*|supplementary|"
    r"author\s+contributions?|contribuci\w*\s+de\s+los\s+autores|"
    r"funding|financiaci\w*|competing\s+interests?|conflict\w*\s+of\s+interest|"
    r"conflicto\s+de\s+intereses|ethics\s+(?:statement|approval|declarations?)|"
    r"ethical\s+(?:approval|statement|considerations|compliance|declarations?)|^(?:\d+\.?\s+)?ethics|cumplimiento\s+[eé]tico|"
    r"data\s+availability|objetos\s+de\s+ciencia\s+abierta|declarations?)\b",
    re.I,
)


def heading_level(block: dict, body_size: float) -> int:
    """0 = not a heading, else 1..3."""
    text = block["text"]
    if len(block["lines"]) > 3 or not (3 <= len(text) <= 120):
        return 0
    if sum(c.isalpha() for c in text) < 3 or CAPTION_RE.match(text):
        return 0
    if text.endswith((",", ";")):
        return 0
    if NOT_HEADING_RE.search(text):
        return 0
    if re.search(r"[^\W\d_]\d{1,2}(?:,\d{1,2})*\*?$", text):
        return 0

    big = block["size"] >= body_size * 1.15
    bold = block["bold"] >= 0.8
    numbered = NUMBERED_HEADING_RE.match(text)

    if KNOWN_HEADING_RE.match(text) or RESEARCH_GAP_HEADING_RE.match(text):
        return 1
    if numbered and (bold or big) and not text.endswith("."):
        return min(numbered.group(1).count(".") + 1, 3)
    if big and len(text) <= 100 and not text.endswith("."):
        return 1 if block["size"] >= body_size * 1.3 else 2
    if (len(block["lines"]) == 1 and text.isupper() and 2 <= len(text.split()) <= 8
            and sum(c.isalpha() for c in text) >= 6 and not any(c.isdigit() for c in text)
            and not text.endswith(".")):
        return 1
    if (bold and len(block["lines"]) == 1 and len(text) <= 80 and text[0].isupper()
            and not text.endswith(".") and 1 <= len(text.split()) <= 12
            and sum(c.isdigit() for c in text) <= 3):
        return 1 if (text.isupper() and len(text) >= 4) else 2
    return 0


def merge_adjacent_headings(blocks: list[dict]) -> list[dict]:
    """A long title/heading wrapped over several blocks -> one heading."""
    out: list[dict] = []
    for b in blocks:
        prev = out[-1] if out else None
        if (prev is not None and b["kind"] == "text" and prev["kind"] == "text"
                and b["heading_level"] and prev["heading_level"] == b["heading_level"]
                and abs(b["size"] - prev["size"]) < 0.6
                and b["bbox"][1] - prev["bbox"][3] < 0.8 * b["size"]
                and not prev["text"].rstrip().endswith((".", "?", "!", ":"))
                and not any(KNOWN_HEADING_RE.match(x["text"]) or NUMBERED_HEADING_RE.match(x["text"])
                            for x in (prev, b))):
            prev["text"] = prev["text"] + " " + b["text"]
            prev["lines"] = prev["lines"] + b["lines"]
            prev["bbox"] = (min(prev["bbox"][0], b["bbox"][0]), prev["bbox"][1],
                            max(prev["bbox"][2], b["bbox"][2]), max(prev["bbox"][3], b["bbox"][3]))
            continue
        out.append(b)
    return out


def section_kind(heading: str, prev_kind: str) -> str:
    h = re.sub(r"^(\d+(\.\d+)*|[IVX]+|[A-Z])[.)]?\s+", "", heading.strip().lower())
    if RESEARCH_GAP_HEADING_RE.match(heading.strip()):
        return "research_gap"
    if len(h.split()) > 8:
        return "references" if prev_kind == "references" else "other"
    if REFERENCES_RE.match(h):
        return "references"
    rules = [
        ("abstract", "abstract"),
        ("аннотац", "abstract"),
        ("abstrak", "abstract"),
        ("resumen", "abstract"),
        ("résumé", "abstract"),
        ("resumo", "abstract"),
        ("ограничен", "limitations"),
        ("keterbatasan", "limitations"),
        ("limitacion", "limitations"),
        ("limitación", "limitations"),
        ("limites", "limitations"),
        ("limitation", "limitations"),
        ("limita", "limitations"),
        ("saran", "future_work"),
        ("future", "future_work"),
        ("recommendation", "future_work"),
        ("outlook", "future_work"),
        ("заключен", "conclusion"),
        ("вывод", "conclusion"),
        ("kesimpulan", "conclusion"),
        ("consideraciones finales", "conclusion"),
        ("considerações finais", "conclusion"),
        ("final remarks", "conclusion"),
        ("concluding remarks", "conclusion"),
        ("conclus", "conclusion"),
        ("благодарн", "acknowledgments"),
        ("agradec", "acknowledgments"),
        ("acknowledg", "acknowledgments"),
        ("appendix", "appendix"),
        ("supplement", "appendix"),
        ("введен", "introduction"),
        ("pendahuluan", "introduction"),
        ("introducci", "introduction"),
        ("introdu", "introduction"),
        ("introduction", "introduction"),
        ("objective", "introduction"),
        ("overview", "introduction"),
        ("tinjauan pustaka", "related_work"),
        ("kajian", "related_work"),
        ("related work", "related_work"),
        ("literature", "related_work"),
        ("background", "related_work"),
        ("preliminar", "related_work"),
        ("experimental setup", "methods"),
        ("experimental setting", "methods"),
        ("experiment setup", "methods"),
        ("experimental design", "methods"),
        ("evaluation setup", "methods"),
        ("evaluation metric", "methods"),
        ("evaluation protocol", "methods"),
        ("evaluation method", "methods"),
        ("implementation detail", "methods"),
        ("data analysis", "methods"),
        ("результат", "results"),
        ("hasil", "results"),
        ("resultado", "results"),
        ("résultat", "results"),
        ("result", "results"),
        ("evaluation", "results"),
        ("ablation", "results"),
        ("error analysis", "results"),
        ("performance analysis", "results"),
        ("метод", "methods"),
        ("metode", "methods"),
        ("metodolog", "methods"),
        ("méthode", "methods"),
        ("method", "methods"),
        ("approach", "methods"),
        ("materials", "methods"),
        ("data collection", "methods"),
        ("dataset", "methods"),
        ("proposed", "methods"),
        ("architecture", "methods"),
        ("framework", "methods"),
        ("experiment", "results"),
        ("finding", "results"),
        ("обсужден", "discussion"),
        ("pembahasan", "discussion"),
        ("discusi", "discussion"),
        ("discuss", "discussion"),
        ("implication", "discussion"),
        ("challenge", "discussion"),
    ]
    for needle, kind in rules:
        if needle in h:
            return kind
    return "references" if prev_kind == "references" else "other"


def merge_paragraphs(items: list[tuple[str, str]]) -> list[str]:
    """Re-join paragraphs cut by a column or page break (never touches tables)."""
    paras: list[list[str]] = []
    for kind, text in items:
        if (kind == "text" and paras and paras[-1][0] == "text"
                and not re.search(r'[.!?:;)\]"\u201d\u2019]$', paras[-1][1])
                and text[:1].islower()):
            prev = paras[-1][1]
            if prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha():
                paras[-1][1] = prev[:-1] + text
            else:
                paras[-1][1] = prev + " " + text
        else:
            paras.append([kind, text])
    return [t for _, t in paras]


_OWN = r"(?:our|this|the proposed)"
_WHAT = r"(?:study|work|approach|method|model|framework|system|research|experiment)"
# phrases that clearly talk about THIS paper's limitations
OWN_LIMITATION_RE = re.compile(
    r"\b(?:limitations? (?:of|in) (?:this|our|the (?:present|proposed|current))|"
    + _OWN + r" " + _WHAT + r" (?:still |also |currently )?(?:is limited|struggles|fails|cannot|can not|"
    r"suffers|has difficulty|has (?:a few |few |several |some )?limitations)|"
    r"(?:was |were )?observed to have (?:a few |few |some |several )?limitations|"
    r"(?:acknowledge|note|highlight|mention)(?:s|d)? (?:several |some |a few |the )?limitations|"
    r"(?:limitation|drawback|shortcoming|weakness(?:es)?)s? of " + _OWN + r")\b|"
    r"(?:^|(?<=[.\n] ))limitations(?: and future (?:work|directions))?[.:]", re.I | re.M)
# generic phrases: may describe OTHER papers when found in introduction / related work
GENERIC_LIMITATION_RE = re.compile(
    r"\b(?:(?:a|one|the|main|key|major|primary|potential|notable|inherent) (?:such )?(?:limitation|drawback|shortcoming|caveat)|"
    r"limitations? (?:of|in) the current|(?:still )?(?:has|have|face[sd]?|suffer(?:s|ed)? from) (?:a few |few |some |several )?limitations|"
    r"limitations? (?:include|are|remain))\b", re.I)
FUTURE_WORK_RE = re.compile(
    r"\b(future (?:work|research|studies|directions)|in the future,? we|we (?:plan|intend) to)\b", re.I)
KEY_FINDINGS_RE = re.compile(
    r"\b(?:we (?:show|demonstrate|find|found|observe) that|"
    r"results (?:show|demonstrate|indicate|suggest|reveal)|outperform(?:s|ed|ing)?|"
    r"achiev(?:es|ed|ing) [^.\n]{0,60}?\d)", re.I)


def section_signals(text: str, kind: str = "other") -> list[str]:
    """Content cues for RAG retrieval (limitations, future work, key findings)."""
    others_work = kind in {"introduction", "related_work", "abstract"}
    out = []
    if OWN_LIMITATION_RE.search(text) or (not others_work and GENERIC_LIMITATION_RE.search(text)):
        out.append("limitation")
    if FUTURE_WORK_RE.search(text):
        out.append("future_work")
    if kind != "related_work" and KEY_FINDINGS_RE.search(text):
        out.append("key_findings")
    return out


SECTION_NUMBER_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+\S")
MAIN_NUMBER_RE = re.compile(r"^(?:\d{1,2}\.?|[IVX]+\.)\s+[A-Z]")
UNNUMBERED_OK = {"abstract", "references", "acknowledgments", "appendix", "limitations",
                 "future_work", "conclusion", "research_gap"}


def _plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def clean_headings(page_items: list[tuple[int, dict]], title: str) -> None:
    """Demote false headings: title parts, author names, figure labels, table cells."""
    heads = [(p, b) for p, b in page_items if b["kind"] == "text" and b["heading_level"]]
    numbered_doc = sum(bool(MAIN_NUMBER_RE.match(b["text"])) for _, b in heads) >= 3
    has_start = any(p <= 3 and section_kind(b["text"], "other") in {"abstract", "introduction"}
                    for p, b in heads)
    plain_title = _plain(title)
    started = in_refs = False
    for page_no, b in heads:
        text = b["text"]
        kind = section_kind(text, "other")
        known = bool(KNOWN_HEADING_RE.match(text))
        numbered = bool(SECTION_NUMBER_RE.match(text))
        title_part = page_no == 1 and len(_plain(text).split()) >= 3 and _plain(text) in plain_title
        if kind in {"abstract", "introduction"} and (known or numbered) and not in_refs:
            started = True
        if title_part:
            b["heading_level"] = 0
        elif in_refs:
            if kind in {"abstract", "introduction"}:
                b["heading_level"] = 0
        elif has_start and not started and page_no == 1 and not (known or numbered):
            b["heading_level"] = 0
        elif numbered_doc and not numbered and kind not in UNNUMBERED_OK:
            b["heading_level"] = 0
        if b["heading_level"] and kind == "references":
            in_refs = True


def build_sections(page_items: list[tuple[int, dict]]) -> list[dict]:
    """page_items: (page_no, block) in reading order across the whole document."""
    sections: list[dict] = []
    stack: list[str] = []
    kind_stack: list[str] = []
    seen_refs = False
    cur = {
        "heading": "",
        "level": 0,
        "path": "",
        "kind": "front_matter",
        "raw_kind": "front_matter",
        "page_start": 1,
        "page_end": 1,
        "items": [],
    }

    inheritable = {
        "methods",
        "results",
        "discussion",
        "limitations",
        "future_work",
        "related_work",
    }

    def close():
        paras = merge_paragraphs(cur["items"])
        text = "\n\n".join(paras).strip()
        if text:
            sigs = [] if cur["kind"] == "references" else section_signals(text, cur["kind"])
            sections.append({
                "heading": cur["heading"],
                "level": cur["level"],
                "path": cur["path"],
                "kind": cur["kind"],
                "raw_kind": cur["raw_kind"],
                "page_start": cur["page_start"],
                "page_end": cur["page_end"],
                "word_count": len(text.split()),
                "has_table": any(k == "table" for k, _ in cur["items"]),
                "has_incomplete_table": "(incomplete table:" in text,
                "kind_inferred": False,
                "has_limitation_cue": (cur["kind"] == "limitations") or ("limitation" in sigs),
                "text": text,
                "signals": sigs,
            })

    for page_no, b in page_items:
        if b["kind"] == "text" and b["heading_level"]:
            close()
            heading_txt = b["text"].strip()
            level = b["heading_level"]

            is_top_numbered = bool(
                re.match(r"^(?:\d{1,2}|[IVX]+)[.)]?\s+[A-Za-zÀ-ÖØ-öø-ÿ]", heading_txt)
            )
            if is_top_numbered and "." not in heading_txt.split()[0]:
                level = 1

            stack = stack[: level - 1] + [heading_txt]
            name_kind = section_kind(heading_txt, cur["kind"])
            raw_kind = name_kind

            is_admin = bool(ADMIN_OR_META_RE.search(heading_txt))
            parent_kind = kind_stack[level - 2] if (level >= 2 and len(kind_stack) >= level - 1) else None
            sibling_kind = kind_stack[level - 1] if (level >= 2 and len(kind_stack) >= level) else None

            if is_admin:
                if "acknowledg" in heading_txt.lower() or "agradec" in heading_txt.lower():
                    kind = "acknowledgments"
                elif (
                    "appendix" in heading_txt.lower()
                    or "anexo" in heading_txt.lower()
                    or "supplement" in heading_txt.lower()
                ):
                    kind = "appendix"
                else:
                    kind = "other"
            elif name_kind in {
                "limitations",
                "future_work",
                "abstract",
                "introduction",
                "methods",
                "results",
                "discussion",
                "conclusion",
                "related_work",
            }:
                if name_kind == "introduction" and level >= 2 and not re.search(
                    r"\b(introduction|overview|background)\b", heading_txt, re.I
                ):
                    kind = parent_kind if parent_kind in inheritable else "other"
                else:
                    kind = name_kind
            elif name_kind == "other":
                if level >= 2 and parent_kind in inheritable:
                    kind = parent_kind
                elif level >= 2 and sibling_kind in inheritable:
                    kind = sibling_kind
                else:
                    kind = "other"
            else:
                kind = name_kind

            if section_kind(heading_txt, "other") == "references":
                kind, seen_refs = "references", True
            elif (seen_refs or cur["kind"] == "appendix" or parent_kind == "appendix") and kind not in {
                "limitations", "future_work", "acknowledgments"
            }:
                if kind in {"references", "other"} and seen_refs:
                    stack = [heading_txt]
                kind = "appendix"

            kind_stack = kind_stack[: level - 1] + [kind]
            cur = {
                "heading": heading_txt,
                "level": level,
                "path": " > ".join(stack),
                "kind": kind,
                "raw_kind": raw_kind,
                "page_start": page_no,
                "page_end": page_no,
                "items": [],
            }
        else:
            text = b["text"] if b["kind"] == "text" else f"[TABLE]\n{b['text']}\n[/TABLE]"
            cur["items"].append((b["kind"], text))
            cur["page_end"] = page_no
    close()
    infer_method_sections(sections)
    return sections


def infer_method_sections(sections: list[dict]) -> None:
    """Method sections are often named after the method ("3 SceneBooth"). Unnamed top-level
    sections between introduction / related work and the first results section -> methods."""
    kinds = [s["kind"] for s in sections]
    if "results" not in kinds:  # surveys, essays: do not guess
        return
    end = kinds.index("results")
    start = next((i for i, k in enumerate(kinds[:end]) if k in {"introduction", "related_work"}), None)
    if start is None:
        return
    inside = False
    for s in sections[start + 1:end]:
        guessable = s["kind"] == "other" and not ADMIN_OR_META_RE.search(s["heading"])
        if s["level"] == 1:
            inside = guessable
        if inside and guessable:
            s["kind"], s["kind_inferred"] = "methods", True


def format_sections_summary(record: dict) -> str:
    """Format detected sections for console inspection during parsing."""
    secs = record.get("sections", [])
    if not secs:
        return "    (no sections detected)"
    lines = []
    for s in secs:
        sig = f" | signals={','.join(s['signals'])}" if s.get("signals") else ""
        tbl = " | has_table" if s.get("has_table") else ""
        heading = s.get("path") or s.get("heading") or "(front_matter)"
        wc = s.get("word_count", len(s.get("text", "").split()))
        lines.append(
            f"    - [{s.get('kind', 'other')}] {heading} "
            f"(p.{s.get('page_start')}-{s.get('page_end')}, {wc}w{tbl}{sig})"
        )
    return "\n".join(lines)


def abstract_fallback(sections: list[dict]) -> str:
    """No 'abstract' heading found -> first long paragraph of the front matter."""
    if any(s["kind"] == "abstract" for s in sections):
        return ""
    for s in sections[:3]:
        if s["kind"] in {"front_matter", "other"}:
            for para in s["text"].split("\n\n"):
                if 400 <= len(para) <= 3000 and not para.startswith("[TABLE]"):
                    return para
    return ""


def apply_abstract_fallback(sections: list[dict]) -> str:
    """Move the fallback paragraph into its own `abstract` section so the chunker sees it."""
    para = abstract_fallback(sections)
    if not para:
        return ""
    for i, s in enumerate(sections[:3]):
        parts = s["text"].split("\n\n")
        if s["kind"] in {"front_matter", "other"} and s["page_start"] <= 2 and para in parts:
            parts.remove(para)
            new = dict(s, heading="", path="", level=0, kind="abstract", kind_inferred=True,
                       text=para, word_count=len(para.split()), has_table=False,
                       has_incomplete_table=False, has_limitation_cue=False,
                       signals=section_signals(para, "abstract"), page_end=s["page_start"])
            new["has_limitation_cue"] = "limitation" in new["signals"]
            s["text"] = "\n\n".join(parts).strip()
            s["word_count"] = len(s["text"].split())
            s["signals"] = section_signals(s["text"], s["kind"])
            s["has_limitation_cue"] = "limitation" in s["signals"]
            sections.insert(i + 1, new)
            if not s["text"]:
                del sections[i]
            return para
    return ""


def paper_coverage(sections: list[dict]) -> dict:
    """Which of the four things the research tool needs were located in this paper."""
    kinds = {s["kind"] for s in sections}
    return {
        "summary": bool(kinds & {"abstract", "conclusion"}),
        "methods": "methods" in kinds,
        "results": bool(kinds & {"results", "discussion"}),
        "limitations": any(s["has_limitation_cue"] for s in sections if s["kind"] != "references"),
    }


def render_page(blocks: list[dict]) -> str:
    parts = []
    for b in blocks:
        if b["kind"] == "table":
            parts.append(f"[TABLE]\n{b['text']}\n[/TABLE]")
        elif b["heading_level"]:
            parts.append("#" * (b["heading_level"] + 1) + " " + b["text"])
        else:
            parts.append(b["text"])
    return "\n\n".join(parts).strip()


LONG_TOKEN_RE = re.compile(r"[A-Za-z]{25,}")
TABLE_CAPTION_RE = re.compile(r"(?m)^(?:TABLE|Table)\s+(?:\d+|[IVX]+)\s*(?:[.:]|$)")


def repair_glued_blocks(blocks: list[dict], plumber_page) -> bool:
    changed = False
    px0, ptop, px1, pbottom = plumber_page.bbox
    for b in blocks:
        if b["kind"] != "text" or not LONG_TOKEN_RE.search(b["text"]):
            continue
        x0, y0, x1, y1 = b["bbox"]
        box = (max(x0 - 1, px0), max(y0 - 1, ptop), min(x1 + 1, px1), min(y1 + 1, pbottom))
        try:
            raw = plumber_page.crop(box).extract_text(x_tolerance=1.5, y_tolerance=3) or ""
        except Exception:
            continue
        alt = normalize_text(join_lines(raw.splitlines()))
        old_n, new_n = (len(re.sub(r"[\s-]", "", t)) for t in (b["text"], alt))
        if (0.85 * old_n <= new_n <= 1.15 * old_n
                and len(LONG_TOKEN_RE.findall(alt)) < len(LONG_TOKEN_RE.findall(b["text"]))):
            b["text"] = alt
            changed = True
    return changed


# --------------------------------------------------------------------------- #
# Main parsing
# --------------------------------------------------------------------------- #

def parse_pdf_file(
    fitz,
    pdfplumber,
    pdf_path: Path,
    state_lookup: dict[str, dict],
    candidates_lookup: dict[str, dict],
    pdfs_root: Path,
    use_tables: bool = True,
):
    file_stem = pdf_path.stem.lower()
    state_meta = state_lookup.get(file_stem, {})
    source_id = state_meta.get("paper_id") or file_stem

    cand_meta = {}
    for k in list(id_keys(source_id)) + [file_stem]:
        if k in candidates_lookup:
            cand_meta = candidates_lookup[k]
            break

    rel_name = str(pdf_path.relative_to(pdfs_root)).replace("\\", "/")

    # ---- pass 1: raw blocks for every page --------------------------------- #
    raw_pages = []
    with fitz.open(pdf_path) as doc:
        pdf_title = ((doc.metadata or {}).get("title") or "").strip()
        for page in doc:
            raw_pages.append({
                "w": page.rect.width,
                "h": page.rect.height,
                "blocks": extract_page_blocks(page),
            })

    size_counter: Counter = Counter()
    for p in raw_pages:
        for b in p["blocks"]:
            size_counter[round(b["size"], 1)] += b["chars"]
    body_size = size_counter.most_common(1)[0][0] if size_counter else 10.0
    noise_keys = find_margin_noise(raw_pages)

    # ---- pass 2: tables, ordering, headings -------------------------------- #
    pages, page_items, missed_table_pages = [], [], []
    total_chars = total_garbled = total_tables = 0

    pl_ctx = pdfplumber.open(pdf_path) if pdfplumber else nullcontext()
    with pl_ctx as pl_doc:
        pl_pages = pl_doc.pages if pl_doc else []

        for idx, rp in enumerate(raw_pages):
            w, h = rp["w"], rp["h"]
            plumber_page = pl_pages[idx] if idx < len(pl_pages) else None
            blocks = [b for b in rp["blocks"] if not is_noise(b, h, noise_keys)]

            tables = []
            if use_tables and plumber_page is not None:
                tables = extract_tables(plumber_page, w, h)
            if tables:
                blocks = [b for b in blocks
                          if not any(overlap_ratio(b["bbox"], t["bbox"]) > 0.5 for t in tables)]
                for t in tables:
                    blocks.append({"kind": "table", "bbox": t["bbox"], "rows": t["rows"],
                                   "text": table_text(t["rows"]), "heading_level": 0})

            for b in blocks:
                if b["kind"] == "text":
                    b["heading_level"] = heading_level(b, body_size)
            blocks = merge_adjacent_headings(order_blocks(blocks, w))

            text = render_page(blocks)
            method = "pymupdf"

            if plumber_page is not None and glued_ratio(text) > 0.02:
                if repair_glued_blocks(blocks, plumber_page):
                    text, method = render_page(blocks), "pymupdf+pdfplumber_repair"

            if TABLE_CAPTION_RE.search(text) and not tables:
                missed_table_pages.append(idx + 1)

            if plumber_page is not None:
                try:
                    plumber_page.flush_cache()
                except Exception:
                    pass

            math_chars, garbled = count_quality_chars(text)
            total_chars += len(text)
            total_garbled += garbled
            total_tables += len(tables)
            page_items.extend((idx + 1, b) for b in blocks)

            pages.append({
                "page": idx + 1,
                "text": text,
                "needs_ocr": len(text.strip()) < 30,
                "tables": [{"bbox": [round(v, 1) for v in t["bbox"]], "rows": t["rows"]}
                           for t in tables],
                "extraction": method,
                "math_chars": math_chars,
                "garbled_chars": garbled,
            })

    cand_title = cand_meta.get("title", "") or pdf_title
    clean_headings(page_items, cand_title)
    for p in pages:
        p["text"] = render_page([b for n, b in page_items if n == p["page"]])
    sections = build_sections(page_items)
    fallback = apply_abstract_fallback(sections)

    # ---- document-level quality ------------------------------------------- #
    ocr_pages = sum(1 for p in pages if p["needs_ocr"])
    warnings = []
    if pages and ocr_pages / len(pages) > 0.3:
        warnings.append("many pages have no text layer (scanned PDF) -> run OCR (e.g. ocrmypdf)")
    if total_chars and total_garbled / total_chars > 0.005:
        warnings.append("garbled math/font characters -> consider Marker or Nougat for this PDF")
    n_headings = sum(1 for s in sections if s["heading"])
    if n_headings < 2:
        warnings.append("almost no headings detected -> chunk by pages/paragraphs")
    elif not any(s["kind"] not in {"front_matter", "other"} for s in sections):
        warnings.append("headings found but none matched standard names (see kind='other')")

    kinds = {s["kind"] for s in sections}
    if any(s["kind"] == "abstract" and len(s["text"]) > 10000 for s in sections):
        warnings.append("abstract section is unusually long -> check section detection")

    bad_tables = sum(missing_labels(t["rows"]) for p in pages for t in p["tables"])

    body_kinds = {"introduction", "methods", "results", "discussion", "conclusion"}
    if pages and ocr_pages / len(pages) > 0.3:
        status = "needs_ocr"
    elif warnings or (len(pages) >= 4 and not kinds & body_kinds):
        status = "review"
    else:
        status = "ok"

    source_url = state_meta.get("source_url", "")
    pub_date = cand_meta.get("publication_date", "")
    pub_year = infer_publication_year(
        cand_meta.get("publication_year", ""),
        pub_date=pub_date,
        url=source_url,
    )

    return {
        "status": status,
        "source_id": source_id,
        "source_name": rel_name,
        "source_url": source_url,
        "pdf_hash": file_stem,
        "title": cand_title,
        "publication_year": pub_year,
        "publication_date": pub_date,
        "doi": cand_meta.get("doi", ""),
        "num_pages": len(pages),
        "pages": pages,
        "sections": sections,
        "abstract_fallback": fallback,
        "coverage": paper_coverage(sections),
        "quality": {
            "body_font_size": body_size,
            "chars": total_chars,
            "tables": total_tables,
            "tables_missing_labels": bad_tables,
            "has_references": "references" in kinds,
            "ocr_pages": ocr_pages,
            "garbled_chars": total_garbled,
            "removed_header_footer_patterns": len(noise_keys),
            "table_caption_without_table_pages": missed_table_pages,
        },
        "warnings": warnings,
        "parser_version": PARSER_VERSION,
    }


def write_json(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                             suffix=".tmp", delete=False)
    staging = Path(out.name)
    try:
        with out:
            json.dump(record, out, ensure_ascii=False, indent=2)
            out.write("\n")
        staging.replace(path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


def write_preview(path: Path, record: dict):
    """Human-readable markdown to eyeball the parsing quality."""
    lines = [f"# {record['title'] or record['source_name']}", "",
             f"- source_id: {record['source_id']}",
             f"- year: {record.get('publication_year') or 'N/A'}",
             f"- pages: {record['num_pages']}  |  tables: {record['quality']['tables']}"
             f"  |  ocr_pages: {record['quality']['ocr_pages']}",
             f"- warnings: {record['warnings'] or 'none'}", "",
             "## SECTIONS DETECTED", ""]
    for s in record["sections"]:
        sig = f" signals={s['signals']}" if s.get("signals") else ""
        sig += " (inferred)" if s.get("kind_inferred") else ""
        wc = s.get("word_count", len(s.get("text", "").split()))
        lines.append(f"- [{s['kind']}] {s['path'] or '(front matter)'} "
                     f"(p{s['page_start']}-{s['page_end']}, {wc}w, {len(s['text'])} chars){sig}")
    if record.get("abstract_fallback"):
        lines += ["", "## ABSTRACT (fallback)", "", record["abstract_fallback"]]
    lines += ["", "---", ""]
    for p in record["pages"]:
        lines += [f"<!-- PAGE {p['page']} ({p['extraction']}) -->", p["text"], ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def import_libs():
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    try:
        import pdfplumber
    except ImportError:
        pdfplumber = None
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    fitz.TOOLS.mupdf_display_errors(False)
    return fitz, pdfplumber


def process_one(job: dict) -> dict:
    """Parse one PDF (runs in a worker process)."""
    try:
        fitz, pdfplumber = import_libs()
        record = parse_pdf_file(
            fitz, pdfplumber, job["pdf"], job["state"], job["candidates"],
            job["root"], use_tables=job["tables"],
        )
        write_json(job["out"], record)
        if job["preview"]:
            write_preview(job["out"].parent / "_preview" / (job["out"].stem + ".md"), record)
        return {
            "ok": True,
            "name": job["out"].name,
            "status": record["status"],
            "pages": record["num_pages"],
            "year": record.get("publication_year") or "",
            "sections_summary": format_sections_summary(record) if job.get("show_sections") else "",
        }
    except Exception as error:
        return {"ok": False, "name": str(job["pdf"]), "error": f"{type(error).__name__}: {error}"}


def is_current(path: Path) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("parser_version") == PARSER_VERSION
    except Exception:
        return False


def write_report(output: Path):
    """report.csv over every parsed JSON, so weak files are easy to find."""
    fields = ["source_id", "status", "pages", "ocr_pages", "tables", "tables_missing_labels",
              "missed_table_pages", "has_references", "has_abstract", "has_signals",
              "has_summary", "has_methods", "has_results", "has_limitations",
              "publication_date", "publication_year", "title", "kinds", "warnings", "source_name"]
    totals: Counter = Counter()
    with (output / "report.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for path in sorted(output.glob("*.json")):
            try:
                r = json.loads(path.read_text(encoding="utf-8"))
                q = r["quality"]
                kinds = {s["kind"] for s in r["sections"]}
                writer.writerow({
                    "source_id": r["source_id"], "status": r.get("status", "old_version"),
                    "pages": r["num_pages"], "ocr_pages": q["ocr_pages"], "tables": q["tables"],
                    "tables_missing_labels": q.get("tables_missing_labels", 0),
                    "missed_table_pages": len(q.get("table_caption_without_table_pages", [])),
                    "has_references": q.get("has_references", "references" in kinds),
                    "has_abstract": "abstract" in kinds or bool(r.get("abstract_fallback")),
                    "has_signals": any(s.get("signals") for s in r["sections"])
                                   or bool(kinds & {"limitations", "future_work"}),
                    **{f"has_{k}": v for k, v in r.get("coverage", {}).items()},
                    "publication_date": r.get("publication_date", ""),
                    "publication_year": r.get("publication_year", ""), "title": r.get("title", ""),
                    "kinds": ",".join(sorted(kinds)),
                    "warnings": " | ".join(r["warnings"]), "source_name": r["source_name"],
                })
                totals[r.get("status", "old_version")] += 1
            except Exception as error:
                print(f"report: skipped {path.name}: {error}", file=sys.stderr)
    print(f"Status totals: {dict(totals)}  ->  {output / 'report.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdfs_dir", type=Path,
                        help="Local directory containing PDFs (e.g. ...\\batch-2\\pdfs)")
    parser.add_argument("--state-dir", type=Path, default=None,
                        help="State dir or parent folder (default: <pdfs_dir>/../state if it exists)")
    parser.add_argument("--candidates", type=Path,
                        default=ROOT / "data" / "candidates.jsonl",
                        help="Optional candidates.jsonl to enrich title and publication_year")
    parser.add_argument("--limit", type=int, default=20,
                        help="Maximum PDFs to parse (0 = all, default: 20)")
    parser.add_argument("--random", action="store_true",
                        help="Pick a random sample of --limit PDFs instead of the first ones")
    parser.add_argument("--seed", type=int, default=42, help="Seed for --random")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "parsed",
                        help="Output directory for parsed JSON files")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip PDFs whose output JSON already exists (same parser_version)")
    parser.add_argument("--shard", type=str, default=None, metavar="K/N",
                        help="Process only every N-th PDF starting at K (e.g. 0/4, 1/4, 2/4, 3/4) "
                             "so several terminals can run in parallel")
    parser.add_argument("--no-tables", action="store_true",
                        help="Skip table extraction (faster)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel processes (e.g. 4)")
    parser.add_argument("--preview", action="store_true",
                        help="Also write <output>/_preview/<id>.md to eyeball the result")
    parser.add_argument("--show-sections", action="store_true",
                        help="Print detected sections for each parsed file")
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be 0 or positive.")
    if not args.pdfs_dir.exists():
        parser.error(f"PDFs directory not found: {args.pdfs_dir}")

    try:
        _, pdfplumber = import_libs()
    except ImportError:
        parser.exit(1, "Install PyMuPDF first: python -m pip install pymupdf\n")
    if pdfplumber is None:
        print("WARNING: pdfplumber not installed -> no tables "
              "(python -m pip install pdfplumber)", file=sys.stderr)

    pdf_files = sorted(args.pdfs_dir.rglob("*.pdf"))
    if args.shard:
        try:
            shard_k, shard_n = (int(x) for x in args.shard.split("/"))
            assert 0 <= shard_k < shard_n
        except Exception:
            parser.error("--shard must look like K/N with 0 <= K < N, e.g. 0/4")
        pdf_files = pdf_files[shard_k::shard_n]
    if not pdf_files:
        parser.exit(1, f"No PDF files found under {args.pdfs_dir}\n")

    state_dir = args.state_dir
    if state_dir is None and (args.pdfs_dir.parent / "state").exists():
        state_dir = args.pdfs_dir.parent / "state"

    state_lookup = load_state_lookup(state_dir)
    candidates_lookup = load_candidates_lookup(args.candidates)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"state entries: {len(state_lookup)} | candidates entries: {len(candidates_lookup)}")

    jobs, skipped = [], 0
    for pdf_path in pdf_files:
        file_stem = pdf_path.stem.lower()
        state_meta = state_lookup.get(file_stem, {})
        paper_id = state_meta.get("paper_id") or file_stem
        safe_id = re.sub(r'[<>:"/\\|?*]', "_", paper_id)
        out_path = args.output / f"{safe_id}.json"
        if args.skip_existing and out_path.exists() and is_current(out_path):
            skipped += 1
            continue
        keys = id_keys(paper_id) | {file_stem}
        jobs.append({
            "pdf": pdf_path, "out": out_path, "root": args.pdfs_dir,
            "state": {file_stem: state_meta},
            "candidates": {k: candidates_lookup[k] for k in keys if k in candidates_lookup},
            "tables": not args.no_tables,
            "preview": args.preview,
            "show_sections": args.show_sections,
        })
    if args.limit > 0 and len(jobs) > args.limit:
        if args.random:
            jobs = random.Random(args.seed).sample(jobs, args.limit)
        else:
            jobs = jobs[:args.limit]
    print(f"to parse: {len(jobs)} | skipped (already parsed): {skipped} | workers: {args.workers}")

    written, failed = 0, 0
    error_log = args.output / "errors.log"
    error_log.unlink(missing_ok=True)

    def handle(i: int, res: dict):
        nonlocal written, failed
        if res["ok"]:
            written += 1
            yr = f" | year={res['year']}" if res.get("year") else ""
            print(f"[{i}/{len(jobs)}] {res['name']} | pages={res['pages']}{yr} {res['status']}")
            if args.show_sections and res.get("sections_summary"):
                print(res["sections_summary"])
        else:
            failed += 1
            print(f"[{i}/{len(jobs)}] FAILED {res['name']}: {res['error']}", file=sys.stderr)
            with error_log.open("a", encoding="utf-8") as f:
                f.write(f"{res['name']}\t{res['error']}\n")

    if args.workers <= 1:
        for i, job in enumerate(jobs, 1):
            handle(i, process_one(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_one, job): job for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    res = future.result()
                except Exception as error:
                    res = {"ok": False, "name": str(futures[future]["pdf"]), "error": repr(error)}
                handle(i, res)

    print(f"Parsed {written} PDFs into {args.output} | failed: {failed}")
    write_report(args.output)


if __name__ == "__main__":
    sys.exit(main())
