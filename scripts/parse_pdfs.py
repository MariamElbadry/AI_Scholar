"""Parse a small sample of PDFs from a public Google Drive folder."""

import argparse
from html.parser import HTMLParser
from itertools import islice
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DRIVE = "https://drive.google.com"
TIMEOUT = 30


class FolderListing(HTMLParser):
    """Pair each Drive file link with the filename displayed inside it."""

    def __init__(self):
        super().__init__()
        self.files = {}
        self.file_id = None
        self.title = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            match = re.fullmatch(
                r"https://drive\.google\.com/file/d/([\w-]+)/view(?:\?.*)?",
                attrs.get("href") or "",
                flags=re.ASCII,
            )
            self.file_id = match[1] if match else None
        if self.file_id and "flip-entry-title" in (attrs.get("class") or "").split():
            self.title = []

    def handle_data(self, data):
        if self.title is not None:
            self.title.append(data)

    def handle_endtag(self, tag):
        if tag == "div" and self.title is not None:
            name = "".join(self.title).strip()
            if name.lower().endswith(".pdf"):
                self.files.setdefault(self.file_id, name)
            self.title = None
        if tag == "a":
            self.file_id = None


def folder_id(link):
    url = urlsplit(link)
    match = re.fullmatch(r"/drive/(?:u/\d+/)?folders/([\w-]+)/?", url.path, re.ASCII)
    if url.scheme != "https" or url.netloc != "drive.google.com" or not match:
        raise argparse.ArgumentTypeError("Enter a Google Drive folder sharing link.")
    return match[1]


def list_pdfs(source_folder_id):
    listing = FolderListing()
    with urlopen(f"{DRIVE}/embeddedfolderview?id={source_folder_id}", timeout=TIMEOUT) as response:
        listing.feed(response.read().decode("utf-8"))
    listing.close()
    return listing.files.items()


def extract_tables(page):
    for table in page.find_tables():
        left, top, right, bottom = table.bbox
        # A ruled table can omit the outer vertical border. When the top and
        # bottom rules agree, try closing the grid at their endpoints.
        rules = [
            edge for edge in page.horizontal_edges
            if edge["x0"] <= left + 2 and edge["x1"] >= right - 2
        ]
        top_rules = [edge for edge in rules if abs(edge["top"] - top) <= 2]
        bottom_rules = [edge for edge in rules if abs(edge["top"] - bottom) <= 2]
        for upper in top_rules:
            lower = next(
                (edge for edge in bottom_rules
                 if abs(edge["x0"] - upper["x0"]) <= 2
                 and abs(edge["x1"] - upper["x1"]) <= 2),
                None,
            )
            if lower is None:
                continue
            outer_left = min(left, upper["x0"], lower["x0"])
            outer_right = max(right, upper["x1"], lower["x1"])
            if left - outer_left <= 3 and outer_right - right <= 3:
                continue
            cropped = page.crop(
                (max(page.bbox[0], outer_left), top, min(page.bbox[2], outer_right), bottom)
            )
            expanded = cropped.find_table({
                "explicit_vertical_lines": [cropped.bbox[0], cropped.bbox[2]],
            })
            if expanded and len(expanded.rows) == len(table.rows) and len(expanded.columns) > len(table.columns):
                table = expanded
                break
        yield {"bbox": list(table.bbox), "rows": table.extract()}


def parse_pdf(pdfplumber, pdf_stream, file_id, name):
    pages = []
    with pdfplumber.open(pdf_stream) as pdf:
        for page in pdf.pages:
            text = (page.extract_text() or "").strip()
            pages.append({
                "page": page.page_number,
                "text": text,
                "needs_ocr": not text,
                "tables": list(extract_tables(page)),
            })
    return {
        "source_id": file_id,
        "source_name": name,
        "source_url": f"{DRIVE}/file/d/{file_id}/view",
        "pages": pages,
    }


def download_and_parse(pdfplumber, file_id, name):
    url = f"{DRIVE}/uc?export=download&id={file_id}"
    with urlopen(url, timeout=TIMEOUT) as response, TemporaryFile() as pdf:
        header = response.read(5)
        if header != b"%PDF-":
            raise ValueError("Drive did not return a PDF. Check sharing or download restrictions.")
        pdf.write(header)
        shutil.copyfileobj(response, pdf)
        pdf.seek(0)
        return parse_pdf(pdfplumber, pdf, file_id, name)


def write_json(path, record):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            suffix=".tmp", delete=False) as output:
        staging = Path(output.name)
        try:
            json.dump(record, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.close()
            staging.replace(path)
        finally:
            output.close()
            staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Table detection is heuristic. Reading order can vary on multi-column pages, "
               "and borderless, merged-cell, and multi-page tables may require manual review. "
               "Pages with no extracted text are flagged for later OCR.",
    )
    parser.add_argument("folder_url", type=folder_id, help="Public Drive folder sharing link")
    parser.add_argument("--limit", type=int, default=10, help="Maximum PDFs to attempt (default: 10)")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "parsed",
                        help="Output directory (default: checkout's data/parsed)")
    parser.add_argument("--list-only", action="store_true", help="List the sample without downloading PDFs")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive.")
    if not args.list_only:
        try:
            import pdfplumber
        except ImportError:
            parser.exit(1, "Install the parser dependency with: python -m pip install pdfplumber==0.11.9\n")

    try:
        files = list(islice(list_pdfs(args.folder_url), args.limit))
    except (OSError, UnicodeError) as error:
        parser.exit(1, f"Could not read the Drive folder: {error}\n")
    if not files:
        parser.exit(1, "No PDFs found in the public folder listing. Check the link and sharing settings.\n")
    if args.list_only:
        for file_id, name in files:
            print(f"{file_id}\t{name}")
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    written = 0
    for file_id, name in files:
        path = args.output / f"{file_id}.json"
        try:
            record = download_and_parse(pdfplumber, file_id, name)
            write_json(path, record)
        except Exception as error:
            print(f"{name} ({file_id}): {error}", file=sys.stderr)
            continue
        written += 1
        print(f"Wrote {path}")
    print(f"Wrote {written} of {len(files)} JSON files.")
    return int(written != len(files))


if __name__ == "__main__":
    sys.exit(main())
