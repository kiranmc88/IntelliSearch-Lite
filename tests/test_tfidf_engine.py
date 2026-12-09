"""
Unit and AppTest tests for Stage 4 TF-IDF Vectorization and UI integration.
"""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
import pymupdf
from streamlit.testing.v1 import AppTest

from src.pdf_extractor import extract_multiple_pdfs
from src.text_preprocessing import preprocess_documents
from src.tfidf_engine import (
    TFIDFEngineError,
    build_tfidf_index,
    get_document_term_matrix,
    get_term_score_in_document,
    get_term_tfidf_scores,
    get_vocabulary,
    transform_query,
)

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


class TestTFIDFEngine(unittest.TestCase):
    """Test suite for `src.tfidf_engine`."""

    def test_tfidf_index_construction_from_stage3_pipeline(self) -> None:
        """TF-IDF index builds cleanly from Stage 2 extraction -> Stage 3 preprocessing."""
        pdf1 = create_pdf_bytes(["Information retrieval uses TF-IDF weighting."])
        pdf2 = create_pdf_bytes(["Vector space models rank matching documents."])

        extracted = extract_multiple_pdfs([("doc1.pdf", pdf1), ("doc2.pdf", pdf2)])
        preprocessed = preprocess_documents(extracted["documents"])
        index = build_tfidf_index(preprocessed)

        self.assertEqual(index["num_documents"], 2)
        self.assertEqual([d["filename"] for d in index["documents"]], ["doc1.pdf", "doc2.pdf"])
        self.assertEqual([d["doc_id"] for d in index["documents"]], [0, 1])

        rows, cols = index["matrix_shape"]
        self.assertEqual(rows, 2)
        self.assertEqual(cols, index["vocabulary_size"])
        self.assertGreater(cols, 0)

    def test_vocabulary_generation_and_matrix_dimensions(self) -> None:
        """Vocabulary is sorted and DataFrame dimensions respect bounds."""
        docs = [
            {"filename": "a.pdf", "pages": [{"page_number": 1, "tokens": ["alpha", "beta", "gamma"]}]},
            {"filename": "b.pdf", "pages": [{"page_number": 1, "tokens": ["beta", "delta"]}]},
        ]
        index = build_tfidf_index(docs)
        vocab = get_vocabulary(index)

        self.assertEqual(vocab, ["alpha", "beta", "delta", "gamma"])
        self.assertEqual(index["matrix_shape"], (2, 4))

        full_df = get_document_term_matrix(index)
        self.assertEqual(full_df.shape, (2, 4))
        self.assertEqual(list(full_df.columns), ["alpha", "beta", "delta", "gamma"])

        # Preview slicing limits rows and columns accurately.
        limited_df = get_document_term_matrix(index, max_docs=1, max_terms=2)
        self.assertEqual(limited_df.shape, (1, 2))

        selected_df = get_document_term_matrix(index, terms=["gamma", "alpha"])
        self.assertEqual(list(selected_df.columns), ["gamma", "alpha"])

    def test_tfidf_score_correctness_controlled_dataset(self) -> None:
        """Verify exact TF-IDF math, IDF weighting, and L2 normalization on a controlled corpus."""
        # Doc 0: ["common", "unique_a"]
        # Doc 1: ["common", "unique_b"]
        # Scikit-learn smooth_idf=True, norm="l2":
        # idf("common") = ln((1 + 2) / (1 + 2)) + 1 = 1.0
        # idf("unique_a") = ln((1 + 2) / (1 + 1)) + 1 = ln(1.5) + 1
        docs = [
            {"filename": "doc_a.pdf", "tokens": ["common", "unique_a"]},
            {"filename": "doc_b.pdf", "tokens": ["common", "unique_b"]},
        ]
        index = build_tfidf_index(docs)

        score_common = get_term_score_in_document(index, "common", 0)
        score_unique_a = get_term_score_in_document(index, "unique_a", 0)
        score_unique_b_in_a = get_term_score_in_document(index, "unique_b", 0)

        # Rare term in Doc 0 must outweigh term appearing in both documents.
        self.assertGreater(score_unique_a, score_common)
        self.assertEqual(score_unique_b_in_a, 0.0)

        # Verify exact values against Scikit-learn formula.
        expected_idf_common = 1.0
        expected_idf_unique = math.log(3.0 / 2.0) + 1.0
        norm = math.sqrt(expected_idf_common**2 + expected_idf_unique**2)
        self.assertAlmostEqual(score_common, expected_idf_common / norm, places=6)
        self.assertAlmostEqual(score_unique_a, expected_idf_unique / norm, places=6)

        # Each non-empty row in Scikit-learn TfidfVectorizer is L2-normalized.
        row_vec = index["tfidf_matrix"].getrow(0).toarray().ravel()
        self.assertAlmostEqual(float(np.linalg.norm(row_vec)), 1.0, places=6)

        # Top term for doc 0 should be unique_a.
        top_doc0 = get_term_tfidf_scores(index, top_n=2, doc_id=0)
        self.assertEqual(top_doc0[0]["term"], "unique_a")

    def test_query_vectorization(self) -> None:
        """Queries are preprocessed and transformed into the same TF-IDF vector space."""
        docs = [
            {"filename": "ir.pdf", "tokens": ["inform", "retriev", "rank"]},
            {"filename": "ml.pdf", "tokens": ["machin", "learn", "model"]},
        ]
        index = build_tfidf_index(docs)

        q_res = transform_query(index, "Information retrieval and unknownterm!")
        self.assertEqual(q_res["preprocessed_tokens"], ["inform", "retriev", "unknownterm"])
        self.assertEqual(q_res["query_vector"].shape, (1, 6))
        self.assertEqual(q_res["non_zero_count"], 2)
        matched_names = [item["term"] for item in q_res["matched_terms"]]
        self.assertEqual(set(matched_names), {"inform", "retriev"})
        self.assertEqual(q_res["unmatched_terms"], ["unknownterm"])
        self.assertAlmostEqual(q_res["vector_norm"], 1.0, places=4)

        # Empty query produces a zero vector cleanly.
        empty_q = transform_query(index, "   ")
        self.assertEqual(empty_q["non_zero_count"], 0)
        self.assertEqual(empty_q["vector_norm"], 0.0)

    def test_empty_document_and_invalid_input_handling(self) -> None:
        """Mixed valid + zero-token documents keep alignment; invalid/empty inputs raise TFIDFEngineError."""
        docs = [
            {"filename": "valid.pdf", "pages": [{"page_number": 1, "tokens": ["vector", "space"]}]},
            {"filename": "stopwords_only.pdf", "pages": [{"page_number": 1, "tokens": []}]},
        ]
        index = build_tfidf_index(docs)
        self.assertEqual(index["num_documents"], 2)
        self.assertEqual(index["empty_documents"], ["stopwords_only.pdf"])

        # Empty document row should have all zeros.
        empty_row = index["tfidf_matrix"].getrow(1).toarray().ravel()
        self.assertEqual(float(np.sum(empty_row)), 0.0)

        with self.assertRaises(TFIDFEngineError):
            build_tfidf_index([])
        with self.assertRaises(TFIDFEngineError):
            build_tfidf_index(None)

    def test_empty_vocabulary_handling(self) -> None:
        """Raise clear TFIDFEngineError when all documents contain no valid tokens."""
        docs = [
            {"filename": "blank1.pdf", "pages": [{"page_number": 1, "tokens": []}]},
            {"filename": "blank2.pdf", "pages": [{"page_number": 1, "tokens": []}]},
        ]
        with self.assertRaises(TFIDFEngineError) as ctx:
            build_tfidf_index(docs)
        self.assertIn("empty", str(ctx.exception).lower())

    def test_duplicate_document_handling(self) -> None:
        """Duplicate content and duplicate filenames are indexed cleanly with preserved filenames."""
        docs = [
            {"filename": "notes.pdf", "tokens": ["tfidf", "index", "search"]},
            {"filename": "notes.pdf", "tokens": ["tfidf", "index", "search"]},
            {"filename": "other.pdf", "tokens": ["cosine", "model"]},
        ]
        index = build_tfidf_index(docs)

        self.assertEqual(index["num_documents"], 3)
        self.assertEqual(
            [d["filename"] for d in index["documents"]],
            ["notes.pdf", "notes.pdf", "other.pdf"],
        )
        self.assertEqual(
            [d["display_name"] for d in index["documents"]],
            ["notes.pdf", "notes.pdf (2)", "other.pdf"],
        )
        self.assertEqual(index["duplicate_filenames"], ["notes.pdf"])

        # Identical documents produce identical TF-IDF vectors.
        vec0 = index["tfidf_matrix"].getrow(0).toarray()
        vec1 = index["tfidf_matrix"].getrow(1).toarray()
        self.assertTrue(np.allclose(vec0, vec1))


class TestAppStage4Integration(unittest.TestCase):
    """Streamlit AppTest verification for Stage 4 TF-IDF Vectorization UI."""

    def test_app_initial_render_includes_tfidf_section(self) -> None:
        """Initial app render shows Stage 4 TF-IDF section with zero metrics."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        self.assertFalse(at.exception)
        headers = [h.value for h in at.header]
        self.assertIn("3. TF-IDF Vectorization", headers)

        metrics_by_label = {m.label: m.value for m in at.metric}
        self.assertEqual(int(metrics_by_label["Total Indexed Documents"]), 0)
        self.assertEqual(int(metrics_by_label["Vocabulary Size"]), 0)

    def test_app_renders_tfidf_metrics_tables_and_query_preview(self) -> None:
        """App builds TF-IDF index, renders tables/charts, and previews query vectorization."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["extracted_docs"] = [
            {
                "filename": "ir_intro.pdf",
                "total_pages": 1,
                "empty_pages": [],
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Information retrieval uses TF-IDF weighting and indexing.",
                    }
                ],
            },
            {
                "filename": "vector_space.pdf",
                "total_pages": 1,
                "empty_pages": [],
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Vector space models represent documents with term weights.",
                    }
                ],
            },
        ]
        at.run()

        self.assertFalse(at.exception)
        tfidf_index = at.session_state["tfidf_index"]
        self.assertIsNotNone(tfidf_index)
        self.assertEqual(tfidf_index["num_documents"], 2)
        self.assertGreater(tfidf_index["vocabulary_size"], 0)

        metrics_by_label = {m.label: m.value for m in at.metric}
        self.assertEqual(int(metrics_by_label["Total Indexed Documents"]), 2)
        self.assertGreater(int(metrics_by_label["Vocabulary Size"]), 0)
        self.assertGreaterEqual(len(at.dataframe), 2)

        # Exercise the Query Vectorization Preview input.
        at.text_input[0].input("information retrieval").run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
