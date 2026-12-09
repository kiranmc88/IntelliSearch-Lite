"""
PDF Validation and Text Extraction Module (Stage 2).

Uses PyMuPDF (`pymupdf`) to validate uploaded PDF files and extract text
page-by-page while preserving document filenames and 1-indexed page numbers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf


class PDFExtractionError(Exception):
    """Raised when an uploaded PDF fails validation or text extraction."""


def resolve_duplicate_filename(filename: str, seen_counts: dict[str, int]) -> str:
    """
    Generate a unique filename when duplicate filenames appear in a batch.

    Example:
        "paper.pdf" -> "paper.pdf"
        "paper.pdf" (second time) -> "paper (2).pdf"
    """
    clean_name = Path(filename).name or "document.pdf"
    count = seen_counts.get(clean_name, 0) + 1
    seen_counts[clean_name] = count

    if count == 1:
        return clean_name

    path_obj = Path(clean_name)
    return f"{path_obj.stem} ({count}){path_obj.suffix}"


def _read_uploaded_input(file_input: Any) -> tuple[str, bytes]:
    """
    Normalize supported file inputs into `(filename, raw_bytes)`.

    Supports:
    - `(filename, bytes)` tuples (useful in tests and direct calls)
    - Streamlit `UploadedFile` or standard file-like objects with `.read()`
    """
    if isinstance(file_input, tuple) and len(file_input) == 2:
        filename, data = file_input
        if not isinstance(data, (bytes, bytearray)):
            raise PDFExtractionError(f"'{filename}' could not be read as bytes.")
        return str(filename), bytes(data)

    filename = getattr(file_input, "name", "uploaded.pdf")

    if hasattr(file_input, "getvalue"):
        raw_bytes = file_input.getvalue()
    elif hasattr(file_input, "read"):
        if hasattr(file_input, "seek"):
            file_input.seek(0)
        raw_bytes = file_input.read()
    else:
        raise PDFExtractionError(f"Unsupported input type for '{filename}'.")

    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise PDFExtractionError(f"'{filename}' returned invalid binary content.")

    return str(filename), bytes(raw_bytes)


def validate_pdf_bytes(file_bytes: bytes, filename: str) -> None:
    """
    Validate that the provided bytes represent a readable, non-empty PDF file.

    Raises:
        PDFExtractionError: If the file extension is not `.pdf`, bytes are empty,
            the PDF header is missing, or the file is corrupted/encrypted.
    """
    if not filename.lower().endswith(".pdf"):
        raise PDFExtractionError(
            f"'{filename}' is not a PDF file. Only .pdf documents are supported."
        )

    if not file_bytes or len(file_bytes) == 0:
        raise PDFExtractionError(f"'{filename}' is empty (0 bytes).")

    # Check standard PDF magic signature within the first 1024 bytes.
    if b"%PDF-" not in file_bytes[:1024]:
        raise PDFExtractionError(
            f"'{filename}' is not a valid PDF document (missing PDF header)."
        )


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """
    Extract text page-by-page from a single PDF byte stream using PyMuPDF.

    Args:
        file_bytes: Raw binary contents of the PDF file.
        filename: Original or deduplicated filename of the PDF.

    Returns:
        A structured dictionary:
        {
            "filename": "sample.pdf",
            "total_pages": 5,
            "pages": [
                {"page_number": 1, "text": "Extracted page content..."}
            ],
            "empty_pages": [2]
        }

    Raises:
        PDFExtractionError: If the PDF is invalid, corrupted, password-protected,
            has 0 pages, or contains no extractable text across any page.
    """
    validate_pdf_bytes(file_bytes, filename)

    try:
        # Context manager ensures the PyMuPDF Document handle is always closed.
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if not doc.is_pdf:
                raise PDFExtractionError(f"'{filename}' is not a valid PDF document.")

            if doc.needs_pass:
                raise PDFExtractionError(
                    f"'{filename}' is password-protected. Please upload an unlocked PDF."
                )

            total_pages = doc.page_count
            if total_pages == 0:
                raise PDFExtractionError(f"'{filename}' has 0 pages.")

            pages: list[dict[str, Any]] = []
            empty_pages: list[int] = []

            for page_index in range(total_pages):
                page = doc.load_page(page_index)
                raw_text = page.get_text("text") or ""
                cleaned_text = raw_text.strip()
                page_number = page_index + 1

                if not cleaned_text:
                    empty_pages.append(page_number)

                pages.append(
                    {
                        "page_number": page_number,
                        "text": cleaned_text,
                    }
                )

    except PDFExtractionError:
        raise
    except Exception as exc:
        raise PDFExtractionError(
            f"Could not read '{filename}'. The PDF may be corrupted or malformed."
        ) from exc

    # Reject PDFs that have pages but zero extractable text across the entire file.
    has_any_text = any(page["text"] for page in pages)
    if not has_any_text:
        raise PDFExtractionError(
            f"'{filename}' contains no extractable text (all {total_pages} page(s) are empty or image-only)."
        )

    return {
        "filename": filename,
        "total_pages": total_pages,
        "pages": pages,
        "empty_pages": empty_pages,
    }


def extract_multiple_pdfs(file_inputs: list[Any]) -> dict[str, Any]:
    """
    Process a batch of uploaded PDF files independently.

    Invalid or corrupted files are recorded in `errors` without stopping
    extraction for valid PDFs in the same upload batch.

    Args:
        file_inputs: List of Streamlit UploadedFile objects or `(filename, bytes)` tuples.

    Returns:
        Dictionary with keys:
        - `documents`: list of extracted PDF dictionaries
        - `errors`: list of `{"filename": str, "error": str}`
        - `warnings`: list of informational warning strings (e.g. renamed duplicates)
    """
    documents: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    warnings: list[str] = []
    seen_counts: dict[str, int] = {}

    for file_input in file_inputs:
        raw_name = (
            file_input[0]
            if isinstance(file_input, tuple) and len(file_input) == 2
            else getattr(file_input, "name", "uploaded.pdf")
        )
        unique_name = resolve_duplicate_filename(str(raw_name), seen_counts)

        if unique_name != Path(str(raw_name)).name:
            warnings.append(
                f"Duplicate filename '{raw_name}' was renamed to '{unique_name}'."
            )

        try:
            _, file_bytes = _read_uploaded_input(file_input)
            extracted = extract_text_from_pdf(file_bytes, unique_name)
            documents.append(extracted)
        except PDFExtractionError as exc:
            errors.append({"filename": unique_name, "error": str(exc)})
        except Exception as exc:
            errors.append(
                {
                    "filename": unique_name,
                    "error": f"Unexpected error processing '{unique_name}': {exc}",
                }
            )

    return {
        "documents": documents,
        "errors": errors,
        "warnings": warnings,
    }
