"""
Unit and AppTest tests for Stage 3 text preprocessing and UI integration.
"""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import pymupdf
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

from src.pdf_extractor import extract_multiple_pdfs
from src.text_preprocessing import (
    TextPreprocessingError,
    calculate_word_reduction,
    clean_text,
    get_english_stopwords,
    preprocess_documents,
    preprocess_text,
    remove_stopwords,
    stem_tokens,
    to_lowercase,
    tokenize_text,
)


def create_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create an in-memory PDF document with one page per entry in `page_texts`."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestTextPreprocessing(unittest.TestCase):
    """Test suite for `src.text_preprocessing`."""

    def test_lowercase_conversion(self) -> None:
        """All uppercase and mixed-case characters are converted to lowercase."""
        self.assertEqual(to_lowercase("Information RETRIEVAL 2026"), "information retrieval 2026")
        tokens = preprocess_text("Information RETRIEVAL")
        self.assertTrue(all(tok == tok.lower() for tok in tokens))
        self.assertIn("inform", tokens)
        self.assertIn("retriev", tokens)

    def test_special_characters_and_punctuation_preserve_alphanumeric(self) -> None:
        """Special characters are stripped while alphanumeric terms and numbers remain."""
        cleaned = clean_text("tf-idf (v2.0): ranking & scoring @ 100%!!   extra   spaces ")
        self.assertEqual(cleaned, "tf idf v2 0 ranking scoring 100 extra spaces")

        tokens = preprocess_text("TF-IDF (v2.0): Retrieval & Ranking @ 100%!")
        self.assertEqual(tokens, ["tf", "idf", "v2", "0", "retriev", "rank", "100"])

    def test_tokenization_ignores_empty_tokens(self) -> None:
        """Tokenization splits on spaces and produces no empty strings."""
        self.assertEqual(tokenize_text(""), [])
        self.assertEqual(tokenize_text("alpha beta  gamma "), ["alpha", "beta", "gamma"])

    def test_stopword_removal(self) -> None:
        """Common English stopwords are removed from token lists."""
        filtered = remove_stopwords(["this", "is", "an", "information", "retrieval", "system"])
        self.assertEqual(filtered, ["information", "retrieval", "system"])

        tokens = preprocess_text("The models are in the vector space for ranking")
        for stopword in ("the", "are", "in", "for"):
            self.assertNotIn(stopword, tokens)
        self.assertEqual(tokens, ["model", "vector", "space", "rank"])

    def test_stemming_with_porter_stemmer(self) -> None:
        """PorterStemmer reduces morphological variants to common stems."""
        stemmed = stem_tokens(["running", "retrieval", "retrieving", "documents", "studies"])
        self.assertEqual(stemmed, ["run", "retriev", "retriev", "document", "studi"])

    def test_empty_and_whitespace_and_punctuation_only_inputs(self) -> None:
        """Empty, None, whitespace-only, and punctuation-only inputs return []."""
        self.assertEqual(preprocess_text(""), [])
        self.assertEqual(preprocess_text("   \n\t  "), [])
        self.assertEqual(preprocess_text(None), [])
        self.assertEqual(preprocess_text("!!! ??? --- ... @@@"), [])

    def test_missing_nltk_stopwords_graceful_fallback(self) -> None:
        """Missing NLTK stopwords corpus falls back gracefully without crashing."""
        with (
            patch("src.text_preprocessing.nltk.data.find", side_effect=LookupError("missing")),
            patch("src.text_preprocessing.nltk.download", side_effect=OSError("offline")),
        ):
            stop_set, used_fallback = get_english_stopwords(force_reload=True)
            self.assertTrue(used_fallback)
            self.assertIn("the", stop_set)
            tokens = preprocess_text("The documents are retrieved quickly")
            self.assertEqual(tokens, ["document", "retriev", "quickli"])

        # Restore cached NLTK stopwords after mocking.
        get_english_stopwords(force_reload=True)

    def test_invalid_input_and_per_page_error_handling(self) -> None:
        """Non-string input raises TextPreprocessingError; preprocess_documents isolates page errors."""
        with self.assertRaises(TextPreprocessingError):
            preprocess_text(12345)  # type: ignore[arg-type]

        docs = [
            {
                "filename": "sample.pdf",
                "total_pages": 2,
                "empty_pages": [],
                "pages": [
                    {"page_number": 1, "text": "Valid page content for ranking."},
                    {"page_number": 2, "text": "Second page triggers error."},
                ],
            }
        ]

        def side_effect(text: str) -> list[str]:
            if "triggers error" in text:
                raise TextPreprocessingError("Simulated failure")
            return ["valid", "page", "content", "rank"]

        with patch("src.text_preprocessing.preprocess_text", side_effect=side_effect):
            result = preprocess_documents(docs)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["pages"][0]["tokens"], ["valid", "page", "content", "rank"])
        self.assertIsNone(result[0]["pages"][0]["error"])
        self.assertEqual(result[0]["pages"][1]["tokens"], [])
        self.assertIn("Simulated failure", result[0]["pages"][1]["error"])
        self.assertEqual(len(result[0]["errors"]), 1)

    def test_multiple_pdf_document_preprocessing_and_page_preservation(self) -> None:
        """Multiple Stage 2 extracted PDFs preserve filenames, page numbers, original text, and tokens."""
        pdf_one = create_pdf_bytes(
            [
                "Information retrieval systems compute TF-IDF weights.",
                "",
                "Cosine similarity ranks matching documents effectively.",
            ]
        )
        pdf_two = create_pdf_bytes(
            [
                "Stemming reduces words like running and runs.",
                "Stopwords such as the and is are removed.",
            ]
        )

        batch = extract_multiple_pdfs(
            [
                ("ir_notes.pdf", pdf_one),
                ("nlp_basics.pdf", pdf_two),
            ]
        )
        self.assertEqual(batch["errors"], [])

        preprocessed = preprocess_documents(batch["documents"])
        self.assertEqual(len(preprocessed), 2)

        doc1, doc2 = preprocessed
        self.assertEqual(doc1["filename"], "ir_notes.pdf")
        self.assertEqual(doc1["total_pages"], 3)
        self.assertEqual([p["page_number"] for p in doc1["pages"]], [1, 2, 3])
        self.assertIn("TF-IDF", doc1["pages"][0]["text"])
        self.assertEqual(doc1["pages"][0]["tokens"], ["inform", "retriev", "system", "comput", "tf", "idf", "weight"])

        # Blank middle page is preserved cleanly.
        self.assertEqual(doc1["pages"][1]["text"], "")
        self.assertEqual(doc1["pages"][1]["tokens"], [])
        self.assertFalse(doc1["pages"][1]["has_text"])
        self.assertEqual(doc1["pages"][1]["original_word_count"], 0)
        self.assertEqual(doc1["pages"][1]["word_reduction_percentage"], 0.0)

        self.assertEqual(doc2["filename"], "nlp_basics.pdf")
        self.assertEqual([p["page_number"] for p in doc2["pages"]], [1, 2])
        self.assertGreater(doc2["original_word_count"], doc2["processed_token_count"])
        self.assertGreater(doc2["word_reduction_percentage"], 0.0)

    def test_word_reduction_calculation(self) -> None:
        """Word reduction percentage handles zero and normal counts accurately."""
        self.assertEqual(calculate_word_reduction(0, 0), 0.0)
        self.assertEqual(calculate_word_reduction(10, 6), 40.0)
        self.assertEqual(calculate_word_reduction(1, 2), 0.0)


class TestAppStage3Integration(unittest.TestCase):
    """Streamlit AppTest verification for Stage 3 UI integration."""

    def test_app_initial_render(self) -> None:
        """App renders Stage 3 sections cleanly with empty initial state."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        self.assertFalse(at.exception)
        headers = [h.value for h in at.header]
        self.assertIn("1. Upload Academic PDF Documents", headers)
        self.assertIn("2. Text Preprocessing", headers)

        metric_labels = [m.label for m in at.metric]
        self.assertIn("Original Words", metric_labels)
        self.assertIn("Tokens After Preprocessing", metric_labels)
        self.assertIn("Word Reduction", metric_labels)

    def test_app_displays_preprocessed_documents_and_paginates_large_docs(self) -> None:
        """App renders preprocessed metrics, expanders, and pagination for large PDFs."""
        pages = [
            {"page_number": i, "text": f"Information retrieval document page {i} discusses indexing and ranking."}
            for i in range(1, 8)
        ]
        pages.append({"page_number": 8, "text": ""})

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["extracted_docs"] = [
            {
                "filename": "large_lecture.pdf",
                "total_pages": 8,
                "empty_pages": [8],
                "pages": pages,
            }
        ]
        at.run()

        self.assertFalse(at.exception)
        preprocessed_docs = at.session_state["preprocessed_docs"]
        self.assertEqual(len(preprocessed_docs), 1)
        self.assertEqual(preprocessed_docs[0]["filename"], "large_lecture.pdf")
        self.assertEqual(preprocessed_docs[0]["total_pages"], 8)

        # Verify page range selector is rendered instead of dumping all 8 pages at once.
        selectbox_labels = [sb.label for sb in at.selectbox]
        self.assertIn("Select page range", selectbox_labels)

        # Verify metrics show non-zero original words and processed tokens.
        metrics_by_label = {m.label: m.value for m in at.metric}
        self.assertGreater(int(metrics_by_label["Original Words"]), 0)
        self.assertGreater(int(metrics_by_label["Tokens After Preprocessing"]), 0)


if __name__ == "__main__":
    unittest.main()
