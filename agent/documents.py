"""Read written documents with the standard library only.

Text files are returned as they are. Everything else is decoded here: PDF
streams (with or without Flate compression), Word/OpenDocument/EPUB/Office XML
packages, RTF, HTML and, as a best effort, legacy binary Office files.

Images and screenshots are deliberately out of scope: there is no OCR in this
module, so a scanned PDF yields an empty result and a clear error instead of
inventing text.
"""

from __future__ import annotations

import html
import io
import re
import shutil
import subprocess
import zipfile
import zlib
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

MAX_INPUT_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 200_000

PLAIN_SUFFIXES = frozenset(
    {
        ".bat", ".c", ".cfg", ".conf", ".cpp", ".cs", ".css", ".csv", ".go",
        ".h", ".hpp", ".htm", ".html", ".ini", ".ipynb", ".java", ".js",
        ".json", ".jsonl", ".jsx", ".kt", ".log", ".lua", ".md", ".markdown",
        ".mjs", ".org", ".php", ".pl", ".properties", ".ps1", ".py", ".pyi",
        ".r", ".rb", ".rst", ".rs", ".sh", ".sql", ".srt", ".svg", ".swift",
        ".tex", ".toml", ".ts", ".tsv", ".tsx", ".txt", ".vtt", ".xml", ".yaml",
        ".yml", ".zsh",
    }
)
HTML_SUFFIXES = frozenset({".html", ".htm"})
PDF_SUFFIXES = frozenset({".pdf"})
RTF_SUFFIXES = frozenset({".rtf"})
DOCX_SUFFIXES = frozenset({".docx", ".docm"})
PPTX_SUFFIXES = frozenset({".pptx", ".pptm"})
XLSX_SUFFIXES = frozenset({".xlsx", ".xlsm"})
ODF_SUFFIXES = frozenset({".odt", ".ods", ".odp", ".fodt"})
EPUB_SUFFIXES = frozenset({".epub"})
LEGACY_SUFFIXES = frozenset({".doc", ".xls", ".ppt"})

RICH_SUFFIXES = (
    PDF_SUFFIXES
    | RTF_SUFFIXES
    | DOCX_SUFFIXES
    | PPTX_SUFFIXES
    | XLSX_SUFFIXES
    | ODF_SUFFIXES
    | EPUB_SUFFIXES
    | LEGACY_SUFFIXES
)
SUPPORTED_SUFFIXES = PLAIN_SUFFIXES | RICH_SUFFIXES

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"

_BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl",
        "dt", "figcaption", "figure", "footer", "h1", "h2", "h3", "h4", "h5",
        "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
        "table", "td", "th", "tr", "ul",
    }
)


class DocumentError(ValueError):
    """A document could not be decoded into text."""


def is_document(name: str) -> bool:
    """True when the suffix names a written format this module decodes."""
    return Path(name).suffix.lower() in SUPPORTED_SUFFIXES


def is_rich_document(name: str) -> bool:
    """True for formats that need decoding rather than a plain text read."""
    return Path(name).suffix.lower() in RICH_SUFFIXES


def document_kind(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix in PDF_SUFFIXES:
        return "PDF"
    if suffix in DOCX_SUFFIXES or suffix in LEGACY_SUFFIXES and suffix == ".doc":
        return "Word document"
    if suffix in XLSX_SUFFIXES or suffix == ".xls":
        return "spreadsheet"
    if suffix in PPTX_SUFFIXES or suffix == ".ppt":
        return "presentation"
    if suffix in ODF_SUFFIXES:
        return "OpenDocument"
    if suffix in EPUB_SUFFIXES:
        return "EPUB book"
    if suffix in RTF_SUFFIXES:
        return "RTF document"
    if suffix in HTML_SUFFIXES:
        return "web page"
    if suffix in PLAIN_SUFFIXES:
        return "text"
    return "document"


def extract_text(path: str | Path) -> str:
    """Extract the readable text of a document on disk."""
    target = Path(path)
    try:
        data = target.read_bytes()
    except OSError as exc:
        raise DocumentError(f"cannot read {target.name}: {exc}") from exc
    try:
        text = extract_bytes(data, target.name)
    except DocumentError as exc:
        raise DocumentError(f"{target.name}: {exc}") from exc
    return _finish(text)


def extract(data: bytes, name: str) -> str:
    """Extract text from bytes and normalise it for the model."""
    return _finish(extract_bytes(data, name))


def extract_bytes(data: bytes, name: str) -> str:
    """Extract readable text from bytes whose file name supplies the suffix."""
    if len(data) > MAX_INPUT_BYTES:
        raise DocumentError(
            f"{name} is larger than {MAX_INPUT_BYTES // (1024 * 1024)} MB"
        )
    suffix = Path(name).suffix.lower()
    if suffix in HTML_SUFFIXES:
        return _html_text(data)
    if suffix in PLAIN_SUFFIXES:
        return _decode_text(data)
    if suffix in PDF_SUFFIXES:
        return _pdf_text(data)
    if suffix in RTF_SUFFIXES:
        return _rtf_text(data)
    if suffix in DOCX_SUFFIXES:
        return _docx_text(data)
    if suffix in PPTX_SUFFIXES:
        return _pptx_text(data)
    if suffix in XLSX_SUFFIXES:
        return _xlsx_text(data)
    if suffix in ODF_SUFFIXES:
        return _odf_text(data)
    if suffix in EPUB_SUFFIXES:
        return _epub_text(data)
    if suffix in LEGACY_SUFFIXES:
        return _legacy_text(data)
    raise DocumentError(f"unsupported document type {suffix or name!r}")


# -- plain text ------------------------------------------------------------


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _finish(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > MAX_TEXT_CHARS:
        cleaned = cleaned[:MAX_TEXT_CHARS].rstrip()
        cleaned += "\n\n[document truncated here]"
    return cleaned


# -- PDF -------------------------------------------------------------------

_PDF_STREAM = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
_PDF_SKIP = (b"/Image", b"/DCTDecode", b"/JPXDecode", b"/JBIG2Decode")
_PDF_TOKEN = re.compile(
    rb"\((?:\\.|[^\\()])*\)"          # literal string
    rb"|<[0-9A-Fa-f\s]*>"             # hex string
    rb"|\[(?:[^\[\]\\]|\\.)*\]"       # array (TJ)
    rb"|/[^\s/<>\[\](){}%]+"          # name
    rb"|[A-Za-z*'\"]{1,3}"            # operator
    rb"|[-+]?\d*\.?\d+"               # number
)


def _pdf_text(data: bytes) -> str:
    """Collect text operators from every decodable content stream.

    This handles the common case (Flate-compressed text streams, WinAnsi or
    UTF-16 strings). A PDF whose text is drawn through embedded subset fonts
    with custom encodings has no plain string data to recover without parsing
    its CMaps, so it may come back sparse or garbled; there is no OCR fallback.
    """
    if b"%PDF" not in data[:1024]:
        raise DocumentError("not a PDF file")
    # Poppler's extractor understands font encodings and CMaps, which the
    # stream scanner below cannot; use it when it happens to be installed.
    external = _pdftotext(data)
    if external is not None:
        return external
    pieces: list[str] = []
    for match in _PDF_STREAM.finditer(data):
        raw = match.group(1)
        header = data[max(0, match.start() - 400):match.start()]
        if any(marker in header for marker in _PDF_SKIP):
            continue
        if b"/FlateDecode" in header:
            try:
                raw = zlib.decompress(raw)
            except zlib.error:
                continue
        if b"BT" not in raw:
            continue
        pieces.append(_pdf_content_text(raw))
    text = "\n".join(piece for piece in pieces if piece.strip())
    if not text.strip():
        raise DocumentError(
            "no extractable text: the PDF may be a scan or use embedded fonts"
        )
    return text


def _pdftotext(data: bytes) -> str | None:
    program = shutil.which("pdftotext")
    if program is None:
        return None
    try:
        result = subprocess.run(
            [program, "-layout", "-enc", "UTF-8", "-", "-"],
            input=data,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    text = result.stdout.decode("utf-8", errors="replace")
    return text if text.strip() else None


def _pdf_content_text(stream: bytes) -> str:
    out: list[str] = []
    pending: str | None = None

    def flush_string() -> None:
        nonlocal pending
        if pending is None:
            return
        if out and not out[-1].endswith((" ", "\n")) and not pending.startswith(" "):
            out.append(" ")
        out.append(pending)
        pending = None

    for token in _PDF_TOKEN.finditer(stream):
        value = token.group(0)
        if value.startswith(b"("):
            flush_string()
            pending = _pdf_string(value[1:-1])
        elif value.startswith(b"<") and not value.startswith(b"<<") and value.endswith(b">"):
            flush_string()
            pending = _pdf_hex_string(value[1:-1])
        elif value.startswith(b"["):
            flush_string()
            items: list[str] = []
            for item in re.finditer(
                rb"\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]*>|[-+]?\d*\.?\d+",
                value,
            ):
                piece = item.group(0)
                if piece.startswith(b"("):
                    items.append(_pdf_string(piece[1:-1]))
                elif piece.startswith(b"<"):
                    items.append(_pdf_hex_string(piece[1:-1]))
                elif float(piece) <= -100:
                    # Negative kerning wide enough to be a word gap.
                    items.append(" ")
            if items:
                pending = "".join(items)
        elif value == b"BT":
            continue
        elif value in (b"Td", b"TD", b"T*", b"Tm"):
            flush_string()
            if out and not out[-1].endswith("\n"):
                out.append("\n")
        elif value in (b"'", b'"'):
            flush_string()
            out.append("\n")
        elif value in (b"Tj", b"TJ"):
            flush_string()
        elif value.startswith((b"/",)) or re.fullmatch(rb"[-+]?\d*\.?\d+", value):
            continue
        else:
            flush_string()
    flush_string()
    return "".join(out)


def _pdf_string(raw: bytes) -> str:
    result = bytearray()
    index = 0
    escapes = {
        ord("n"): b"\n", ord("r"): b"\r", ord("t"): b"\t", ord("b"): b"\b",
        ord("f"): b"\f", ord("("): b"(", ord(")"): b")", ord("\\"): b"\\",
    }
    while index < len(raw):
        byte = raw[index]
        if byte != 0x5C:  # backslash
            result.append(byte)
            index += 1
            continue
        index += 1
        if index >= len(raw):
            break
        nxt = raw[index]
        if nxt in escapes:
            result.extend(escapes[nxt])
            index += 1
        elif 0x30 <= nxt <= 0x37:
            digits = raw[index:index + 3]
            keep = 0
            while keep < len(digits) and 0x30 <= digits[keep] <= 0x37:
                keep += 1
            result.append(int(digits[:keep], 8) & 0xFF)
            index += keep
        elif nxt in (0x0A, 0x0D):
            index += 1
            if nxt == 0x0D and index < len(raw) and raw[index] == 0x0A:
                index += 1
        else:
            result.append(nxt)
            index += 1
    return _pdf_decode(bytes(result))


def _pdf_hex_string(raw: bytes) -> str:
    digits = re.sub(rb"\s+", b"", raw)
    if len(digits) % 2:
        digits += b"0"
    try:
        return _pdf_decode(bytes.fromhex(digits.decode("ascii")))
    except (ValueError, UnicodeDecodeError):
        return ""


def _pdf_decode(raw: bytes) -> str:
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    if raw.startswith(b"\xff\xfe"):
        return raw[2:].decode("utf-16-le", errors="replace")
    return raw.decode("cp1252", errors="replace")


# -- DOCX / PPTX / XLSX ----------------------------------------------------


def _open_zip(data: bytes, name: str) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise DocumentError(f"{name} is not a valid Office package") from exc


def _xml(zip_file: zipfile.ZipFile, member: str) -> ElementTree.Element | None:
    try:
        raw = zip_file.read(member)
    except KeyError:
        return None
    except OSError as exc:
        raise DocumentError(f"cannot read {member}: {exc}") from exc
    try:
        return ElementTree.fromstring(raw)
    except ElementTree.ParseError as exc:
        raise DocumentError(f"invalid XML in {member}") from exc


def _docx_text(data: bytes) -> str:
    with _open_zip(data, "Word document") as package:
        root = _xml(package, "word/document.xml")
        if root is None:
            raise DocumentError("Word package has no document.xml")
        paragraphs: list[str] = []
        for paragraph in root.iter(f"{_W}p"):
            parts: list[str] = []
            for node in paragraph.iter():
                if node.tag == f"{_W}t" and node.text:
                    parts.append(node.text)
                elif node.tag == f"{_W}tab":
                    parts.append("\t")
                elif node.tag in (f"{_W}br", f"{_W}cr"):
                    parts.append("\n")
            line = "".join(parts).strip()
            if line:
                paragraphs.append(line)
    if not paragraphs:
        raise DocumentError("the Word document contains no text")
    return "\n".join(paragraphs)


def _pptx_text(data: bytes) -> str:
    slides: list[str] = []
    with _open_zip(data, "presentation") as package:
        names = sorted(
            name
            for name in package.namelist()
            if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
        )
        for name in names:
            root = _xml(package, name)
            if root is None:
                continue
            lines = [
                node.text.strip()
                for node in root.iter(f"{_A}t")
                if node.text and node.text.strip()
            ]
            if lines:
                slides.append("\n".join(lines))
    if not slides:
        raise DocumentError("the presentation contains no text")
    return "\n\n".join(slides)


def _xlsx_text(data: bytes) -> str:
    with _open_zip(data, "spreadsheet") as package:
        shared: list[str] = []
        root = _xml(package, "xl/sharedStrings.xml")
        if root is not None:
            for item in root.iter(f"{_S}si"):
                shared.append(
                    "".join(node.text or "" for node in item.iter(f"{_S}t"))
                )
        sheets = sorted(
            name
            for name in package.namelist()
            if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)
        )
        blocks: list[str] = []
        for name in sheets:
            sheet = _xml(package, name)
            if sheet is None:
                continue
            rows: list[str] = []
            for row in sheet.iter(f"{_S}row"):
                cells: list[str] = []
                for cell in row.iter(f"{_S}c"):
                    kind = cell.get("t")
                    if kind == "inlineStr":
                        value = "".join(
                            node.text or "" for node in cell.iter(f"{_S}t")
                        )
                    else:
                        node = cell.find(f"{_S}v")
                        value = node.text if node is not None and node.text else ""
                        if kind == "s" and value.isdigit():
                            index = int(value)
                            value = shared[index] if index < len(shared) else ""
                    cells.append(value)
                if any(cell.strip() for cell in cells):
                    rows.append("\t".join(cells))
            if rows:
                blocks.append("\n".join(rows))
    if not blocks:
        raise DocumentError("the spreadsheet contains no text")
    return "\n\n".join(blocks)


# -- ODF / EPUB ------------------------------------------------------------


def _odf_text(data: bytes) -> str:
    with _open_zip(data, "OpenDocument") as package:
        root = _xml(package, "content.xml")
        if root is None:
            raise DocumentError("OpenDocument package has no content.xml")
        paragraphs: list[str] = []
        for node in root.iter():
            if node.tag in (f"{_TEXT}p", f"{_TEXT}h"):
                text = "".join(node.itertext()).strip()
                if text:
                    paragraphs.append(text)
        if not paragraphs:
            raise DocumentError("the document contains no text")
        return "\n".join(paragraphs)


def _epub_text(data: bytes) -> str:
    with _open_zip(data, "EPUB book") as package:
        names = sorted(
            name
            for name in package.namelist()
            if name.lower().endswith((".xhtml", ".html", ".htm"))
        )
        chapters: list[str] = []
        for name in names:
            try:
                raw = package.read(name)
            except OSError:
                continue
            text = _html_text(raw).strip()
            if text:
                chapters.append(text)
        if not chapters:
            raise DocumentError("the EPUB contains no readable text")
        return "\n\n".join(chapters)


# -- HTML / RTF / legacy ---------------------------------------------------


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _html_text(raw: bytes) -> str:
    parser = _Collector()
    try:
        parser.feed(_decode_text(raw))
    except Exception:  # noqa: BLE001 - HTMLParser is lenient; keep what we got
        return html.unescape(_decode_text(raw))
    return "".join(parser.parts)


_RTF_SKIP_GROUP = re.compile(r"\{\\\*.*?\}", re.DOTALL)
_RTF_CONTROL = re.compile(r"\\([a-zA-Z]+)(-?\d+)? ?")
_RTF_ESCAPED = re.compile(r"\\([\\{}])")


def _rtf_text(data: bytes) -> str:
    raw = data.decode("cp1252", errors="replace")
    raw = _RTF_SKIP_GROUP.sub("", raw)
    out: list[str] = []
    index = 0
    while index < len(raw):
        char = raw[index]
        if char == "\\":
            match = _RTF_CONTROL.match(raw, index)
            if match:
                word = match.group(1)
                if word in ("par", "line", "sect", "page"):
                    out.append("\n")
                elif word == "tab":
                    out.append("\t")
                elif word == "u" and match.group(2):
                    code = int(match.group(2))
                    if code < 0:
                        code += 65536
                    out.append(chr(code))
                    index = match.end()
                    if raw[index:index + 1] == "?":
                        index += 1
                    continue
                index = match.end()
                continue
            if index + 1 < len(raw) and raw[index + 1] == "'":
                digits = raw[index + 2:index + 4]
                try:
                    out.append(bytes([int(digits, 16)]).decode("cp1252"))
                    index += 4
                    continue
                except ValueError:
                    pass
            if index + 1 < len(raw):
                out.append(raw[index + 1])
                index += 2
                continue
            index += 1
        elif char in "{}":
            index += 1
        else:
            out.append(char)
            index += 1
    text = "".join(out)
    if len(text.strip()) < 2:
        raise DocumentError("the RTF document contains no text")
    return text


def _legacy_text(data: bytes) -> str:
    """Best effort for .doc/.xls/.ppt: printable runs from the binary."""
    runs = re.findall(rb"[\x20-\x7e\t\n\r]{4,}", data)
    text = "\n".join(
        run.decode("cp1252", errors="replace").strip() for run in runs
    )
    text = "\n".join(line for line in text.splitlines() if line.strip())
    if len(text.strip()) < 4:
        raise DocumentError(
            "no readable text: legacy binary Office files are only best effort"
        )
    return text
