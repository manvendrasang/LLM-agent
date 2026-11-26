"""Document extraction uses only the standard library, so the fixtures are
built here too: a small compressed PDF, Office/ODF packages and plain text.
"""

from __future__ import annotations

import io
import unittest
import zipfile
import zlib

from agent import documents


def make_pdf(*lines: str) -> bytes:
    body = " ".join(f"({line}) Tj T*" for line in lines)
    content = f"BT /F1 12 Tf 72 720 Td {body} ET".encode("cp1252")
    stream = zlib.compress(content)
    return (
        b"%PDF-1.4\n"
        b"4 0 obj\n<< /Length " + str(len(stream)).encode() +
        b" /Filter /FlateDecode >>\nstream\n" + stream +
        b"\nendstream\nendobj\ntrailer\n<<>>\n%%EOF\n"
    )


def make_zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        for name, data in members.items():
            package.writestr(name, data)
    return buffer.getvalue()


WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def make_docx(*paragraphs: str) -> bytes:
    body = "".join(
        f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs
    )
    xml = (
        f'<w:document xmlns:w="{WORD}"><w:body>{body}</w:body></w:document>'
    ).encode()
    return make_zip({"word/document.xml": xml})


def make_pptx(*lines: str) -> bytes:
    drawer = "http://schemas.openxmlformats.org/drawingml/2006/main"
    runs = "".join(f'<a:t>{line}</a:t>' for line in lines)
    slide = "http://schemas.openxmlformats.org/presentationml/2006/main"
    xml = f'<p:sld xmlns:p="{slide}" xmlns:a="{drawer}">{runs}</p:sld>'.encode()
    return make_zip({"ppt/slides/slide1.xml": xml})


def make_xlsx(*rows: tuple[str, ...]) -> bytes:
    sheet = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    shared = [cell for row in rows for cell in row]
    strings = (
        f'<sst xmlns="{sheet}">'
        + "".join(f"<si><t>{cell}</t></si>" for cell in shared)
        + "</sst>"
    ).encode()
    cells = []
    for row in rows:
        entry = "".join(
            f'<c t="s"><v>{shared.index(cell)}</v></c>' for cell in row
        )
        cells.append(f"<row>{entry}</row>")
    sheet_xml = f'<worksheet xmlns="{sheet}">{"".join(cells)}</worksheet>'.encode()
    return make_zip(
        {"xl/sharedStrings.xml": strings, "xl/worksheets/sheet1.xml": sheet_xml}
    )


def make_odt(*paragraphs: str) -> bytes:
    text = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
    office = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    body = "".join(f"<text:p>{line}</text:p>" for line in paragraphs)
    xml = (
        f'<office:document-content xmlns:office="{office}" '
        f'xmlns:text="{text}">{body}</office:document-content>'
    )
    return make_zip({"content.xml": xml.encode()})


class PlainTextTests(unittest.TestCase):
    def test_markdown_and_code_are_returned_as_written(self):
        text = documents.extract(b"# Title\n\nbody\n", "notes.md")
        self.assertIn("# Title", text)
        self.assertIn("body", text)

    def test_utf16_text_is_decoded(self):
        text = documents.extract("héllo".encode("utf-16"), "notes.txt")
        self.assertIn("héllo", text)

    def test_long_text_is_truncated_with_a_marker(self):
        text = documents.extract(b"x" * (documents.MAX_TEXT_CHARS + 50), "big.txt")
        self.assertLess(len(text), documents.MAX_TEXT_CHARS + 100)
        self.assertIn("[document truncated here]", text)


class PdfTests(unittest.TestCase):
    def test_compressed_text_stream_is_extracted(self):
        text = documents.extract(make_pdf("Hello PDF", "second line"), "a.pdf")
        self.assertIn("Hello PDF", text)
        self.assertIn("second line", text)

    def test_pdf_without_text_explains_why(self):
        with self.assertRaises(documents.DocumentError) as caught:
            documents.extract(b"%PDF-1.4\n%%EOF\n", "scan.pdf")
        self.assertIn("no extractable text", str(caught.exception))

    def test_non_pdf_bytes_are_refused(self):
        with self.assertRaises(documents.DocumentError):
            documents.extract(b"not a pdf at all", "a.pdf")


class OfficeTests(unittest.TestCase):
    def test_docx_paragraphs(self):
        text = documents.extract(make_docx("First paragraph", "Second"), "a.docx")
        self.assertEqual(text.splitlines(), ["First paragraph", "Second"])

    def test_pptx_slide_text(self):
        text = documents.extract(make_pptx("Slide title", "bullet"), "a.pptx")
        self.assertIn("Slide title", text)
        self.assertIn("bullet", text)

    def test_xlsx_cells_resolve_shared_strings(self):
        text = documents.extract(make_xlsx(("name", "value"), ("alpha", "1")), "a.xlsx")
        self.assertIn("name\tvalue", text)
        self.assertIn("alpha\t1", text)

    def test_odt_paragraphs(self):
        text = documents.extract(make_odt("Open document", "second"), "a.odt")
        self.assertEqual(text.splitlines(), ["Open document", "second"])

    def test_epub_chapters(self):
        package = make_zip(
            {"OEBPS/ch1.xhtml": b"<html><body><p>Chapter one</p></body></html>"}
        )
        self.assertIn("Chapter one", documents.extract(package, "book.epub"))


class OtherFormatsTests(unittest.TestCase):
    def test_rtf_control_words_and_newlines(self):
        text = documents.extract(
            rb"{\rtf1\ansi Hello\par World}", "note.rtf"
        )
        self.assertIn("Hello", text)
        self.assertIn("World", text)

    def test_html_tags_are_stripped(self):
        text = documents.extract(
            b"<html><body><h1>Title</h1><p>Body <b>bold</b></p></body></html>",
            "page.html",
        )
        self.assertIn("Title", text)
        self.assertIn("Body bold", text)

    def test_images_are_not_documents(self):
        self.assertFalse(documents.is_document("shot.png"))
        with self.assertRaises(documents.DocumentError):
            documents.extract(b"\x89PNG\r\n", "shot.png")


if __name__ == "__main__":
    unittest.main()
