"""
Unit tests for Stage 2 PDF validation and page-wise text extraction.

All test PDFs are created programmatically in memory using PyMuPDF so no
external dataset files are required.
"""

import io
import unittest

import pymupdf

from src.pdf_extractor import (
    PDFExtractionError,
    extract_multiple_pdfs,
    extract_text_from_pdf,
)


def create_pdf_bytes(page_texts: list[str], password: str | None = None) -> bytes:
    """Create an in-memory PDF document with one page per entry in `page_texts`."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)

    if password:
        pdf_bytes = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=password,
            user_pw=password,
        )
    else:
        pdf_bytes = doc.tobytes()

    doc.close()
    return pdf_bytes


class DummyUploadedFile:
    """Minimal file-like object mimicking Streamlit's UploadedFile."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._buffer = io.BytesIO(data)
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._buffer.getvalue()


class TestPDFExtractor(unittest.TestCase):
    """Test suite for `src.pdf_extractor`."""

    def test_single_page_pdf_extraction(self) -> None:
        """Valid single-page PDF returns expected filename, page count, and text."""
        pdf_bytes = create_pdf_bytes(["Information retrieval uses TF-IDF weighting."])
        result = extract_text_from_pdf(pdf_bytes, "ir_intro.pdf")

        self.assertEqual(result["filename"], "ir_intro.pdf")
        self.assertEqual(result["total_pages"], 1)
        self.assertEqual(len(result["pages"]), 1)
        self.assertEqual(result["pages"][0]["page_number"], 1)
        self.assertIn("TF-IDF", result["pages"][0]["text"])
        self.assertEqual(result["empty_pages"], [])

    def test_multi_page_pdf_extraction_with_empty_page(self) -> None:
        """Multi-page PDF preserves page numbering even when a middle page is blank."""
        pdf_bytes = create_pdf_bytes(
            [
                "Page one discusses vector space models.",
                "",
                "Page three covers cosine similarity ranking.",
            ]
        )
        result = extract_text_from_pdf(pdf_bytes, "lecture_notes.pdf")

        self.assertEqual(result["total_pages"], 3)
        self.assertEqual([p["page_number"] for p in result["pages"]], [1, 2, 3])
        self.assertIn("vector space", result["pages"][0]["text"])
        self.assertEqual(result["pages"][1]["text"], "")
        self.assertIn("cosine similarity", result["pages"][2]["text"])
        self.assertEqual(result["empty_pages"], [2])

    def test_multiple_pdf_documents_and_duplicate_names(self) -> None:
        """Batch extraction processes multiple PDFs and disambiguates duplicate names."""
        file_one = DummyUploadedFile(
            "notes.pdf",
            create_pdf_bytes(["Inverted index data structures."]),
        )
        file_two = DummyUploadedFile(
            "notes.pdf",
            create_pdf_bytes(["Boolean retrieval and term frequency."]),
        )
        file_three = DummyUploadedFile(
            "evaluation.pdf",
            create_pdf_bytes(["Precision and recall metrics."]),
        )

        batch = extract_multiple_pdfs([file_one, file_two, file_three])

        self.assertEqual(len(batch["documents"]), 3)
        self.assertEqual(batch["errors"], [])
        self.assertEqual(
            [doc["filename"] for doc in batch["documents"]],
            ["notes.pdf", "notes (2).pdf", "evaluation.pdf"],
        )
        self.assertEqual(len(batch["warnings"]), 1)

    def test_empty_pdf_handling(self) -> None:
        """Both 0-byte files and blank-page PDFs raise clear PDFExtractionError."""
        with self.assertRaises(PDFExtractionError):
            extract_text_from_pdf(b"", "empty_bytes.pdf")

        blank_pdf = create_pdf_bytes(["", "   "])
        with self.assertRaises(PDFExtractionError) as ctx:
            extract_text_from_pdf(blank_pdf, "blank_pages.pdf")
        self.assertIn("no extractable text", str(ctx.exception))

    def test_invalid_corrupted_and_encrypted_pdf_handling(self) -> None:
        """Non-PDF extensions, corrupted bytes, and encrypted PDFs are handled safely."""
        # Non-PDF extension
        with self.assertRaises(PDFExtractionError):
            extract_text_from_pdf(b"%PDF-1.4 fake", "document.txt")

        # Corrupted bytes with .pdf extension
        with self.assertRaises(PDFExtractionError):
            extract_text_from_pdf(b"not a real pdf binary payload", "corrupt.pdf")

        # Valid header followed by corrupt structure
        with self.assertRaises(PDFExtractionError):
            extract_text_from_pdf(b"%PDF-1.7\ngarbage-corrupted-body", "broken.pdf")

        # Password-protected PDF
        locked_pdf = create_pdf_bytes(["Secret academic content"], password="secret123")
        with self.assertRaises(PDFExtractionError) as ctx:
            extract_text_from_pdf(locked_pdf, "locked.pdf")
        self.assertIn("password-protected", str(ctx.exception))

    def test_batch_continues_when_one_pdf_is_invalid(self) -> None:
        """Invalid PDFs in a batch produce error entries without stopping valid PDFs."""
        valid_file = DummyUploadedFile(
            "valid.pdf",
            create_pdf_bytes(["Page 1 valid text."]),
        )
        corrupt_file = DummyUploadedFile("broken.pdf", b"%PDF-1.4 corrupted-data")
        blank_file = DummyUploadedFile("blank.pdf", create_pdf_bytes([""]))

        batch = extract_multiple_pdfs([valid_file, corrupt_file, blank_file])

        self.assertEqual(len(batch["documents"]), 1)
        self.assertEqual(batch["documents"][0]["filename"], "valid.pdf")
        self.assertEqual(len(batch["errors"]), 2)
        self.assertEqual(
            [err["filename"] for err in batch["errors"]],
            ["broken.pdf", "blank.pdf"],
        )


if __name__ == "__main__":
    unittest.main()
