"""
Unit and AppTest tests for Stage 6 Snippet Extraction with Page References.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import pymupdf
from streamlit.testing.v1 import AppTest

from src.pdf_extractor import extract_multiple_pdfs
from src.ranking import rank_documents
from src.snippet_extractor import (
    SnippetExtractionError,
    attach_snippets_to_ranking,
    extract_snippets_for_documents,
    extract_snippets_from_document,
)
from src.text_preprocessing import preprocess_documents
from src.tfidf_engine import build_tfidf_index

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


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


class TestSnippetExtractor(unittest.TestCase):
    """Test suite for `src.snippet_extractor`."""

    def test_snippet_extraction_and_exact_page_number_from_pdf(self) -> None:
        """Snippets preserve original PDF text and exact 1-indexed page numbers."""
        pdf_bytes = create_pdf_bytes(
            [
                "Page one introduces general computer science topics.",
                "Page two explains TF-IDF weighting and cosine similarity ranking in detail.",
                "Page three summarizes evaluation metrics like precision and recall.",
            ]
        )
        extracted = extract_multiple_pdfs([("ir_lecture.pdf", pdf_bytes)])
        doc = extracted["documents"][0]

        snippets = extract_snippets_from_document(
            doc,
            query="cosine similarity",
            doc_id=0,
            doc_uid="doc_1",
        )

        self.assertEqual(len(snippets), 1)
        snippet = snippets[0]
        self.assertEqual(snippet["doc_id"], 0)
        self.assertEqual(snippet["doc_uid"], "doc_1")
        self.assertEqual(snippet["filename"], "ir_lecture.pdf")
        self.assertEqual(snippet["display_name"], "ir_lecture.pdf")
        # Must accurately report page 2, never page 1.
        self.assertEqual(snippet["page_number"], 2)
        self.assertIn("TF-IDF weighting and cosine similarity ranking", snippet["snippet_text"])
        self.assertEqual(set(snippet["matched_terms"]), {"cosin", "similar"})
        self.assertGreater(snippet["relevance_score"], 0.0)

    def test_query_term_matching_uses_stage3_stemming(self) -> None:
        """Inflected query forms match original text via Stage 3 stemming."""
        doc = {
            "filename": "stemming.pdf",
            "pages": [
                {
                    "page_number": 1,
                    "text": "Information retrieval systems retrieve relevant documents quickly.",
                }
            ],
        }
        snippets = extract_snippets_from_document(doc, query="retrieving relevancy")
        self.assertEqual(len(snippets), 1)
        self.assertIn("retriev", snippets[0]["matched_terms"])
        self.assertIn("relev", snippets[0]["matched_terms"])
        # Original casing/words must be preserved in snippet_text, not stemmed tokens.
        self.assertIn("Information retrieval systems retrieve relevant", snippets[0]["snippet_text"])

    def test_multiple_snippets_ranked_by_relevance(self) -> None:
        """Multiple matching sentences across pages return sorted by snippet relevance."""
        doc = {
            "filename": "multi.pdf",
            "pages": [
                {
                    "page_number": 1,
                    "text": "Vectors represent documents. Cosine measures angles.",
                },
                {
                    "page_number": 2,
                    "text": "Cosine similarity compares vector representations accurately.",
                },
            ],
        }
        snippets = extract_snippets_from_document(
            doc, query="cosine similarity vector", max_snippets=3
        )
        self.assertEqual(len(snippets), 3)
        # Page 2 sentence matches all 3 query terms and must rank first.
        self.assertEqual(snippets[0]["page_number"], 2)
        self.assertEqual(set(snippets[0]["matched_terms"]), {"cosin", "similar", "vector"})
        scores = [s["relevance_score"] for s in snippets]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_duplicate_snippet_elimination(self) -> None:
        """Identical sentences appearing multiple times in a document are deduplicated."""
        doc = {
            "filename": "repeated.pdf",
            "pages": [
                {
                    "page_number": 1,
                    "text": "TF-IDF measures term importance. TF-IDF measures term importance.",
                },
                {
                    "page_number": 2,
                    "text": "TF-IDF measures term importance.",
                },
            ],
        }
        snippets = extract_snippets_from_document(doc, query="importance", max_snippets=5)
        self.assertEqual(len(snippets), 1)
        self.assertEqual(snippets[0]["page_number"], 1)

    def test_empty_stopword_and_unmatched_queries(self) -> None:
        """Empty, stopword-only, and unmatched queries return empty snippet lists."""
        doc = {
            "filename": "sample.pdf",
            "pages": [{"page_number": 1, "text": "Vector space retrieval model."}],
        }
        for bad_query in ("", "   \n ", None, "the and is for of", "quantum astronomy"):
            self.assertEqual(extract_snippets_from_document(doc, bad_query), [])

    def test_empty_page_and_missing_page_text_handling(self) -> None:
        """Blank pages and pages missing 'text' never produce fake snippets."""
        doc = {
            "filename": "sparse.pdf",
            "pages": [
                {"page_number": 1, "text": ""},
                {"page_number": 2},  # missing 'text' key
                {"page_number": 3, "text": None},
                {"page_number": 4, "text": "Cosine similarity appears only on page four."},
            ],
        }
        snippets = extract_snippets_from_document(doc, query="cosine similarity")
        self.assertEqual(len(snippets), 1)
        self.assertEqual(snippets[0]["page_number"], 4)

    def test_duplicate_filenames_remain_distinguishable(self) -> None:
        """Duplicate filenames preserve original filename and distinct doc_id/doc_uid/display_name."""
        docs = [
            {
                "filename": "notes.pdf",
                "pages": [{"page_number": 1, "text": "TF-IDF indexing basics."}],
            },
            {
                "filename": "notes.pdf",
                "pages": [{"page_number": 2, "text": "TF-IDF ranking advanced notes."}],
            },
        ]
        snippets = extract_snippets_for_documents(docs, query="TF-IDF")
        self.assertEqual(len(snippets), 2)
        self.assertEqual(snippets[0]["filename"], "notes.pdf")
        self.assertEqual(snippets[1]["filename"], "notes.pdf")
        self.assertNotEqual(snippets[0]["doc_id"], snippets[1]["doc_id"])
        self.assertNotEqual(snippets[0]["doc_uid"], snippets[1]["doc_uid"])
        self.assertNotEqual(snippets[0]["display_name"], snippets[1]["display_name"])
        self.assertEqual(snippets[0]["page_number"], 1)
        self.assertEqual(snippets[1]["page_number"], 2)

    def test_max_snippet_length_and_match_centering(self) -> None:
        """Long sentences are bounded to max_snippet_length while keeping matched terms visible."""
        long_prefix = " ".join(["background"] * 30)
        sentence = f"{long_prefix} cosine similarity ranking {long_prefix}."
        doc = {
            "filename": "long.pdf",
            "pages": [{"page_number": 1, "text": sentence}],
        }
        snippets = extract_snippets_from_document(
            doc, query="cosine similarity", max_snippet_length=90
        )
        self.assertEqual(len(snippets), 1)
        snippet_text = snippets[0]["snippet_text"]
        self.assertLessEqual(len(snippet_text), 90)
        self.assertIn("cosine similarity", snippet_text)

        with self.assertRaises(SnippetExtractionError):
            extract_snippets_from_document(doc, query="cosine", max_snippet_length=0)
        with self.assertRaises(SnippetExtractionError):
            extract_snippets_from_document(doc, query="cosine", max_snippets=0)

    def test_attach_snippets_to_ranking_keeps_ranking_separate(self) -> None:
        """Stage 5 ranking order/scores remain unchanged when Stage 6 snippets are attached."""
        extracted_docs = [
            {
                "filename": "ir.pdf",
                "total_pages": 2,
                "empty_pages": [],
                "pages": [
                    {"page_number": 1, "text": "Introduction to information retrieval."},
                    {"page_number": 2, "text": "Cosine similarity ranks retrieval results."},
                ],
            },
            {
                "filename": "cooking.pdf",
                "total_pages": 1,
                "empty_pages": [],
                "pages": [
                    {"page_number": 1, "text": "Pasta recipes and baking instructions."},
                ],
            },
        ]
        preprocessed = preprocess_documents(extracted_docs)
        tfidf_index = build_tfidf_index(preprocessed)
        ranking_output = rank_documents(tfidf_index, "cosine similarity")

        enriched = attach_snippets_to_ranking(
            ranking_output["results"],
            extracted_docs,
            "cosine similarity",
        )

        self.assertEqual(len(enriched), 2)
        self.assertEqual(enriched[0]["filename"], "ir.pdf")
        self.assertEqual(enriched[0]["similarity_score"], ranking_output["results"][0]["similarity_score"])
        self.assertEqual(enriched[0]["snippets"][0]["page_number"], 2)
        self.assertEqual(enriched[1]["filename"], "cooking.pdf")
        self.assertEqual(enriched[1]["snippets"], [])


class TestAppStage6Integration(unittest.TestCase):
    """Streamlit AppTest verification for Stage 6 Snippet Extraction UI."""

    def test_app_displays_snippets_with_accurate_page_numbers(self) -> None:
        """Searching extracts and displays snippets with accurate page references."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["extracted_docs"] = [
            {
                "filename": "ir_textbook.pdf",
                "total_pages": 3,
                "empty_pages": [2],
                "pages": [
                    {"page_number": 1, "text": "Preface and syllabus overview."},
                    {"page_number": 2, "text": ""},
                    {
                        "page_number": 3,
                        "text": "Cosine similarity measures document relevance using TF-IDF vectors.",
                    },
                ],
            },
            {
                "filename": "db_notes.pdf",
                "total_pages": 1,
                "empty_pages": [],
                "pages": [
                    {"page_number": 1, "text": "SQL normalization and B-tree indexing."},
                ],
            },
        ]
        at.run()
        self.assertFalse(at.exception)

        headers = [h.value for h in at.header]
        self.assertIn("5. Snippet Extraction with Page References", headers)

        query_inputs = [ti for ti in at.text_input if ti.label == "Enter search query"]
        query_inputs[0].input("cosine similarity").run()
        search_buttons = [btn for btn in at.button if btn.label == "Search"]
        search_buttons[0].click().run()

        self.assertFalse(at.exception)
        snippet_results = at.session_state["snippet_results"]
        self.assertEqual(len(snippet_results), 2)
        top_doc = snippet_results[0]
        self.assertEqual(top_doc["filename"], "ir_textbook.pdf")
        self.assertEqual(len(top_doc["snippets"]), 1)
        self.assertEqual(top_doc["snippets"][0]["page_number"], 3)
        self.assertIn("Cosine similarity measures document relevance", top_doc["snippets"][0]["snippet_text"])

        # Verify page reference appears in rendered markdown.
        markdown_texts = "\n".join(m.value for m in at.markdown)
        self.assertIn("Page 3", markdown_texts)


if __name__ == "__main__":
    unittest.main()
