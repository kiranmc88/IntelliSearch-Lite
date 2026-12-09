"""
Unit and AppTest tests for Stage 5 Cosine Similarity and Document Ranking.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest

from src.ranking import (
    RankingError,
    compute_cosine_similarity,
    rank_documents,
    results_to_dataframe,
)
from src.tfidf_engine import build_tfidf_index, transform_query

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestRanking(unittest.TestCase):
    """Test suite for `src.ranking`."""

    def setUp(self) -> None:
        """Create a small controlled TF-IDF index for deterministic ranking tests."""
        self.controlled_docs = [
            {
                "filename": "ir_basics.pdf",
                "total_pages": 2,
                "tokens": ["inform", "retriev", "tfidf", "rank"],
            },
            {
                "filename": "cosine_notes.pdf",
                "total_pages": 1,
                "tokens": ["cosin", "similar", "vector", "rank", "cosin"],
            },
            {
                "filename": "ml_intro.pdf",
                "total_pages": 3,
                "tokens": ["neural", "network", "deep", "learn"],
            },
        ]
        self.index = build_tfidf_index(self.controlled_docs)

    def test_cosine_similarity_calculation_controlled_vectors(self) -> None:
        """Cosine similarity matches exact dot-product of L2-normalized TF-IDF vectors."""
        query_info = transform_query(self.index, "cosine similarity")
        q_vec = query_info["query_vector"].toarray().ravel()
        d_mat = self.index["tfidf_matrix"].toarray()

        scores = compute_cosine_similarity(query_info["query_vector"], self.index["tfidf_matrix"])

        for i in range(len(self.controlled_docs)):
            d_vec = d_mat[i]
            denom = float(np.linalg.norm(q_vec) * np.linalg.norm(d_vec))
            expected = float(np.dot(q_vec, d_vec) / denom) if denom > 0 else 0.0
            self.assertAlmostEqual(float(scores[i]), expected, places=6)

        # Document 1 ("cosine_notes.pdf") should have the highest cosine similarity.
        self.assertGreater(scores[1], scores[0])
        self.assertEqual(scores[2], 0.0)

    def test_descending_ranking_and_rank_assignment(self) -> None:
        """Documents are ranked descending by similarity with 1-indexed ranks and metadata preserved."""
        output = rank_documents(self.index, "cosine similarity ranking")
        results = output["results"]

        self.assertEqual(len(results), 3)
        self.assertEqual([r["rank"] for r in results], [1, 2, 3])
        self.assertEqual(results[0]["filename"], "cosine_notes.pdf")
        self.assertEqual(results[1]["filename"], "ir_basics.pdf")
        self.assertEqual(results[2]["filename"], "ml_intro.pdf")

        # Scores must be strictly non-increasing.
        scores = [r["similarity_score"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreater(results[0]["similarity_score"], results[1]["similarity_score"])
        self.assertEqual(results[2]["similarity_score"], 0.0)

        # Metadata fields must be preserved.
        for r in results:
            self.assertIn("doc_id", r)
            self.assertIn("doc_uid", r)
            self.assertIn("filename", r)
            self.assertIn("display_name", r)
            self.assertIn("similarity_score", r)
            self.assertIn("rank", r)

    def test_empty_query_handling(self) -> None:
        """Empty, whitespace-only, or None queries produce zero scores safely."""
        for empty_query in ("", "   \t\n ", None):
            output = rank_documents(self.index, empty_query)
            self.assertFalse(output["has_relevant_results"])
            self.assertEqual(output["relevant_count"], 0)
            self.assertEqual(output["non_zero_count"], 0)
            self.assertTrue(all(r["similarity_score"] == 0.0 for r in output["results"]))
            self.assertEqual([r["rank"] for r in output["results"]], [1, 2, 3])

    def test_stopword_only_query(self) -> None:
        """Query containing only English stopwords returns zero similarity safely."""
        output = rank_documents(self.index, "the and is for in on of")
        self.assertEqual(output["preprocessed_tokens"], [])
        self.assertEqual(output["non_zero_count"], 0)
        self.assertFalse(output["has_relevant_results"])
        self.assertTrue(all(r["similarity_score"] == 0.0 for r in output["results"]))

    def test_unmatched_query_terms_zero_similarity(self) -> None:
        """Out-of-vocabulary query terms produce zero similarity scores and unmatched list."""
        output = rank_documents(self.index, "quantum blockchain")
        self.assertEqual(output["matched_terms"], [])
        self.assertEqual(output["unmatched_terms"], ["quantum", "blockchain"])
        self.assertEqual(output["non_zero_count"], 0)
        self.assertFalse(output["has_relevant_results"])
        self.assertTrue(all(r["similarity_score"] == 0.0 for r in output["results"]))

    def test_mixed_matched_and_unmatched_query_terms(self) -> None:
        """Mixed queries match known terms, list unknown terms, and rank matching docs."""
        output = rank_documents(self.index, "neural quantum learning")
        matched_terms = [m["term"] for m in output["matched_terms"]]
        self.assertEqual(set(matched_terms), {"neural", "learn"})
        self.assertEqual(output["unmatched_terms"], ["quantum"])
        self.assertEqual(output["non_zero_count"], 2)
        self.assertTrue(output["has_relevant_results"])
        self.assertEqual(output["relevant_count"], 1)
        self.assertEqual(output["results"][0]["filename"], "ml_intro.pdf")
        self.assertGreater(output["results"][0]["similarity_score"], 0.0)

    def test_empty_documents_in_index(self) -> None:
        """Empty documents in the TF-IDF index receive 0.0 similarity without errors."""
        docs = [
            {"filename": "has_text.pdf", "tokens": ["vector", "search"]},
            {"filename": "empty_doc.pdf", "tokens": []},
        ]
        index = build_tfidf_index(docs)
        output = rank_documents(index, "vector search")

        self.assertEqual(output["results"][0]["filename"], "has_text.pdf")
        self.assertGreater(output["results"][0]["similarity_score"], 0.0)
        self.assertEqual(output["results"][1]["filename"], "empty_doc.pdf")
        self.assertEqual(output["results"][1]["similarity_score"], 0.0)
        self.assertTrue(output["results"][1]["is_empty"])

    def test_duplicate_filenames_preserved_in_ranking(self) -> None:
        """Duplicate filenames preserve original filename and distinct display_name/doc_id."""
        docs = [
            {"filename": "notes.pdf", "tokens": ["tfidf", "vector"]},
            {"filename": "notes.pdf", "tokens": ["neural", "network"]},
        ]
        index = build_tfidf_index(docs)
        output = rank_documents(index, "tfidf")

        self.assertEqual(len(output["results"]), 2)
        self.assertEqual(output["results"][0]["filename"], "notes.pdf")
        self.assertEqual(output["results"][1]["filename"], "notes.pdf")
        self.assertNotEqual(
            output["results"][0]["display_name"],
            output["results"][1]["display_name"],
        )
        self.assertNotEqual(output["results"][0]["doc_id"], output["results"][1]["doc_id"])

    def test_invalid_index_raises_ranking_error(self) -> None:
        """Invalid, incomplete, or mismatched TF-IDF indexes raise RankingError."""
        with self.assertRaises(RankingError):
            rank_documents(None, "test")  # type: ignore[arg-type]

        with self.assertRaises(RankingError):
            rank_documents({}, "test")

        bad_index = dict(self.index)
        bad_index["documents"] = self.index["documents"][:1]  # Mismatched row count
        with self.assertRaises(RankingError):
            rank_documents(bad_index, "test")

    def test_results_to_dataframe(self) -> None:
        """results_to_dataframe builds expected columns and row ordering."""
        output = rank_documents(self.index, "tfidf retrieval")
        df = results_to_dataframe(output)

        self.assertEqual(
            list(df.columns),
            ["Rank", "Document", "Filename", "Doc UID", "Similarity Score"],
        )
        self.assertEqual(len(df), 3)
        self.assertEqual(int(df.iloc[0]["Rank"]), 1)
        self.assertEqual(df.iloc[0]["Filename"], "ir_basics.pdf")


class TestAppStage5Integration(unittest.TestCase):
    """Streamlit AppTest verification for Stage 5 Cosine Similarity & Document Ranking."""

    def _populate_two_docs(self, at: AppTest) -> None:
        at.session_state["extracted_docs"] = [
            {
                "filename": "ir_paper.pdf",
                "total_pages": 1,
                "empty_pages": [],
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Information retrieval uses TF-IDF weighting and cosine similarity ranking.",
                    }
                ],
            },
            {
                "filename": "databases.pdf",
                "total_pages": 1,
                "empty_pages": [],
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Relational database indexing uses B-trees and SQL queries.",
                    }
                ],
            },
        ]

    def test_app_initial_render_includes_ranking_section(self) -> None:
        """Initial render includes the Stage 5 Cosine Similarity & Document Ranking header."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        self.assertFalse(at.exception)
        headers = [h.value for h in at.header]
        self.assertIn("4. Cosine Similarity & Document Ranking", headers)

    def test_app_search_ranks_matching_document_first(self) -> None:
        """Submitting a search query ranks relevant PDFs and updates session state."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        self._populate_two_docs(at)
        at.run()
        self.assertFalse(at.exception)

        # Find Stage 5 search input and Search button by label.
        query_inputs = [ti for ti in at.text_input if ti.label == "Enter search query"]
        search_buttons = [btn for btn in at.button if btn.label == "Search"]
        self.assertEqual(len(query_inputs), 1)
        self.assertEqual(len(search_buttons), 1)

        query_inputs[0].input("cosine similarity ranking").run()
        search_buttons = [btn for btn in at.button if btn.label == "Search"]
        search_buttons[0].click().run()

        self.assertFalse(at.exception)
        ranking_output = at.session_state["ranking_output"]
        self.assertIsNotNone(ranking_output)
        self.assertTrue(ranking_output["has_relevant_results"])
        self.assertEqual(ranking_output["results"][0]["filename"], "ir_paper.pdf")
        self.assertEqual(ranking_output["results"][0]["rank"], 1)
        self.assertGreater(ranking_output["results"][0]["similarity_score"], 0.0)

    def test_app_handles_empty_and_unmatched_queries_gracefully(self) -> None:
        """Empty and unmatched queries display warnings without crashing the app."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        self._populate_two_docs(at)
        at.run()

        # Click Search with empty query
        search_buttons = [btn for btn in at.button if btn.label == "Search"]
        search_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("search query" in w.value.lower() for w in at.warning))

        # Search with unmatched terms
        query_inputs = [ti for ti in at.text_input if ti.label == "Enter search query"]
        query_inputs[0].input("quantum astronomy").run()
        search_buttons = [btn for btn in at.button if btn.label == "Search"]
        search_buttons[0].click().run()

        self.assertFalse(at.exception)
        ranking_output = at.session_state["ranking_output"]
        self.assertFalse(ranking_output["has_relevant_results"])
        self.assertTrue(any("no relevant documents found" in w.value.lower() for w in at.warning))


if __name__ == "__main__":
    unittest.main()
