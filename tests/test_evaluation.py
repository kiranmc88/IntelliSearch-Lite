"""
Unit and AppTest tests for Stage 7 Search Results Refinement and IR Evaluation.
"""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from app import filter_ranked_results, highlight_snippet_markdown
from src.evaluation import (
    EvaluationError,
    evaluate_search_results,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestEvaluationMetrics(unittest.TestCase):
    """Test suite for `src.evaluation` IR metrics."""

    def test_precision_at_k(self) -> None:
        """Precision@K computes (# relevant in top K) / K accurately."""
        retrieved = ["doc_1", "doc_2", "doc_3", "doc_4", "doc_5"]
        relevant = {"doc_1", "doc_3", "doc_5"}

        self.assertAlmostEqual(precision_at_k(retrieved, relevant, k=1), 1.0)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, k=2), 0.5)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, k=3), 2 / 3)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, k=5), 0.6)

    def test_recall_at_k(self) -> None:
        """Recall@K computes (# relevant in top K) / (total relevant) accurately."""
        retrieved = ["doc_1", "doc_2", "doc_3", "doc_4"]
        relevant = {"doc_1", "doc_3", "doc_6"}

        self.assertAlmostEqual(recall_at_k(retrieved, relevant, k=1), 1 / 3)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, k=3), 2 / 3)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, k=4), 2 / 3)

    def test_reciprocal_rank_and_mean_reciprocal_rank(self) -> None:
        """Reciprocal rank and MRR match standard IR definitions."""
        self.assertAlmostEqual(reciprocal_rank(["doc_1", "doc_2"], {"doc_1"}), 1.0)
        self.assertAlmostEqual(reciprocal_rank(["doc_1", "doc_2", "doc_3"], {"doc_2"}), 0.5)
        self.assertAlmostEqual(reciprocal_rank(["doc_1", "doc_2", "doc_3"], {"doc_3"}), 1 / 3)

        mrr = mean_reciprocal_rank(
            [
                (["doc_1", "doc_2"], {"doc_1"}),          # RR = 1.0
                (["doc_1", "doc_2"], {"doc_2"}),          # RR = 0.5
                (["doc_1", "doc_2", "doc_3"], {"doc_4"}), # RR = 0.0
            ]
        )
        self.assertAlmostEqual(mrr, (1.0 + 0.5 + 0.0) / 3)

        mrr_dicts = mean_reciprocal_rank(
            [
                {"retrieved": ["d1", "d2"], "relevant": ["d2"]},
                {"reciprocal_rank": 1.0},
            ]
        )
        self.assertAlmostEqual(mrr_dicts, 0.75)

    def test_empty_retrieved_and_empty_relevant_and_no_match(self) -> None:
        """Empty retrieved sets, empty relevant sets, and 0 hits return 0.0 safely."""
        self.assertEqual(precision_at_k([], {"doc_1"}, k=3), 0.0)
        self.assertEqual(recall_at_k([], {"doc_1"}, k=3), 0.0)
        self.assertEqual(reciprocal_rank([], {"doc_1"}), 0.0)

        self.assertEqual(precision_at_k(["doc_1", "doc_2"], set(), k=2), 0.0)
        self.assertEqual(recall_at_k(["doc_1", "doc_2"], [], k=2), 0.0)
        self.assertEqual(reciprocal_rank(["doc_1", "doc_2"], set()), 0.0)

        self.assertEqual(precision_at_k(["doc_1", "doc_2"], {"doc_9"}, k=2), 0.0)
        self.assertEqual(recall_at_k(["doc_1", "doc_2"], {"doc_9"}, k=2), 0.0)
        self.assertEqual(reciprocal_rank(["doc_1", "doc_2"], {"doc_9"}), 0.0)
        self.assertEqual(mean_reciprocal_rank([]), 0.0)

    def test_invalid_k_values_raise_evaluation_error(self) -> None:
        """Zero, negative, boolean, float, or string K values raise EvaluationError."""
        for bad_k in (0, -1, -5, True, False, 2.5, "3"):
            with self.assertRaises(EvaluationError):
                precision_at_k(["doc_1"], {"doc_1"}, k=bad_k)  # type: ignore[arg-type]
            with self.assertRaises(EvaluationError):
                recall_at_k(["doc_1"], {"doc_1"}, k=bad_k)  # type: ignore[arg-type]
            with self.assertRaises(EvaluationError):
                evaluate_search_results(["doc_1"], {"doc_1"}, k=bad_k)  # type: ignore[arg-type]

    def test_duplicate_ids_are_deduplicated_preserving_rank(self) -> None:
        """Duplicate document IDs in retrieved/relevant do not inflate metrics."""
        retrieved = ["doc_1", "doc_1", "doc_2", "doc_2", "doc_3"]
        relevant = ["doc_1", "doc_1", "doc_3"]

        # Unique retrieved order is ["doc_1", "doc_2", "doc_3"].
        # Top 2 contains doc_1 (relevant) and doc_2 (not relevant) -> P@2 = 1/2 = 0.5, R@2 = 1/2 = 0.5.
        result = evaluate_search_results(retrieved, relevant, k=2)
        self.assertEqual(result["total_retrieved"], 3)
        self.assertEqual(result["total_relevant"], 2)
        self.assertEqual(result["hits_at_k"], 1)
        self.assertAlmostEqual(result["precision_at_k"], 0.5)
        self.assertAlmostEqual(result["recall_at_k"], 0.5)
        self.assertAlmostEqual(result["reciprocal_rank"], 1.0)
        self.assertEqual(result["first_relevant_rank"], 1)

    def test_manual_judgment_evaluation_summary(self) -> None:
        """evaluate_search_results computes all metrics and first relevant rank accurately."""
        metrics = evaluate_search_results(
            retrieved=["doc_2", "doc_1", "doc_3", "doc_4"],
            relevant=["doc_1", "doc_4"],
            k=3,
        )
        self.assertAlmostEqual(metrics["precision_at_k"], 1 / 3)
        self.assertAlmostEqual(metrics["recall_at_k"], 0.5)
        self.assertAlmostEqual(metrics["reciprocal_rank"], 0.5)
        self.assertEqual(metrics["first_relevant_rank"], 2)
        self.assertEqual(metrics["hits_at_k"], 1)


class TestStage7RefinementHelpers(unittest.TestCase):
    """Unit tests for Stage 7 filtering and safe snippet highlighting helpers."""

    def test_filter_ranked_results_top_k_and_threshold(self) -> None:
        """Threshold filters low-scoring docs and Top-K preserves original ranking order."""
        results = [
            {"rank": 1, "doc_uid": "doc_1", "similarity_score": 0.82},
            {"rank": 2, "doc_uid": "doc_2", "similarity_score": 0.45},
            {"rank": 3, "doc_uid": "doc_3", "similarity_score": 0.15},
            {"rank": 4, "doc_uid": "doc_4", "similarity_score": 0.0},
        ]

        filtered, filtered_count = filter_ranked_results(results, top_k=5, min_similarity=0.30)
        self.assertEqual(filtered_count, 2)
        self.assertEqual([d["doc_uid"] for d in filtered], ["doc_1", "doc_2"])

        top1, filtered_count_zero = filter_ranked_results(results, top_k=1, min_similarity=0.0)
        self.assertEqual(filtered_count_zero, 0)
        self.assertEqual([d["doc_uid"] for d in top1], ["doc_1"])

    def test_highlight_snippet_markdown_safe_no_html(self) -> None:
        """Snippet highlighting bolds matched terms safely without HTML tags."""
        original = "Cosine similarity measures TF-IDF vector angles ($100 example)."
        highlighted = highlight_snippet_markdown(original, ["cosin", "similar"])

        self.assertIn("**Cosine**", highlighted)
        self.assertIn("**similarity**", highlighted)
        self.assertIn("\\$100", highlighted)
        self.assertNotIn("<mark>", highlighted)
        self.assertNotIn("<span", highlighted)


class TestAppStage7Integration(unittest.TestCase):
    """Streamlit AppTest verification for Stage 7 refinement and evaluation UI."""

    def _populate_docs(self, at: AppTest) -> None:
        at.session_state["extracted_docs"] = [
            {
                "filename": "ir_notes.pdf",
                "total_pages": 2,
                "empty_pages": [],
                "pages": [
                    {"page_number": 1, "text": "Information retrieval overview."},
                    {
                        "page_number": 2,
                        "text": "Cosine similarity ranks TF-IDF document vectors accurately.",
                    },
                ],
            },
            {
                "filename": "search_basics.pdf",
                "total_pages": 1,
                "empty_pages": [],
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Similarity scoring compares query vectors.",
                    },
                ],
            },
            {
                "filename": "databases.pdf",
                "total_pages": 1,
                "empty_pages": [],
                "pages": [
                    {"page_number": 1, "text": "B-tree indexing and relational SQL joins."},
                ],
            },
        ]

    def test_search_history_refinement_and_snippet_highlighting(self) -> None:
        """Search records history, refines by threshold/Top-K, and highlights snippets."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        self._populate_docs(at)
        at.run()
        self.assertFalse(at.exception)

        # Perform a search
        query_inputs = [ti for ti in at.text_input if ti.label == "Enter search query"]
        query_inputs[0].input("cosine similarity").run()
        search_buttons = [btn for btn in at.button if btn.label == "Search"]
        search_buttons[0].click().run()
        self.assertFalse(at.exception)

        # History recorded
        self.assertEqual(len(at.session_state["search_history"]), 1)
        self.assertEqual(at.session_state["search_history"][0]["query"], "cosine similarity")

        # Highlighted snippet markdown rendered safely
        markdown_blob = "\n".join(m.value for m in at.markdown)
        self.assertIn("**Cosine**", markdown_blob)
        self.assertIn("**similarity**", markdown_blob)

        # Apply minimum similarity threshold slider to filter out 0-score docs
        sim_sliders = [sl for sl in at.slider if sl.label == "Minimum cosine similarity threshold"]
        self.assertEqual(len(sim_sliders), 1)
        sim_sliders[0].set_value(0.10).run()
        self.assertFalse(at.exception)
        self.assertTrue(
            all(doc["similarity_score"] >= 0.10 for doc in at.session_state["refined_results"])
        )
        self.assertLess(len(at.session_state["refined_results"]), 3)

        # Clear search history
        clear_hist_btns = [btn for btn in at.button if btn.label == "Clear History"]
        self.assertEqual(len(clear_hist_btns), 1)
        clear_hist_btns[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["search_history"], [])

    def test_manual_relevance_judgment_evaluation_flow(self) -> None:
        """User manually marks relevant docs and evaluates Precision@K, Recall@K, and MRR."""
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        self._populate_docs(at)
        at.run()

        headers = [h.value for h in at.header]
        self.assertIn("6. IR Evaluation & Relevance Judgments", headers)

        # Retrieve documents for evaluation
        eval_inputs = [ti for ti in at.text_input if ti.label == "Enter evaluation query"]
        self.assertEqual(len(eval_inputs), 1)
        eval_inputs[0].input("cosine similarity").run()

        retrieve_btns = [btn for btn in at.button if btn.label == "Retrieve for Evaluation"]
        retrieve_btns[0].click().run()
        self.assertFalse(at.exception)

        # All manual relevance checkboxes must start unchecked (False)
        rel_boxes = [cb for cb in at.checkbox if cb.label.startswith("Relevant — Rank")]
        self.assertEqual(len(rel_boxes), 3)
        self.assertTrue(all(cb.value is False for cb in rel_boxes))

        # Manually mark Rank #1 as relevant
        rel_boxes[0].check().run()

        save_btns = [btn for btn in at.button if btn.label == "Save Judgment & Evaluate"]
        save_btns[0].click().run()
        self.assertFalse(at.exception)

        eval_history = at.session_state["evaluation_history"]
        self.assertEqual(len(eval_history), 1)
        latest = eval_history[0]
        self.assertEqual(latest["query"], "cosine similarity")
        self.assertEqual(latest["relevant_count"], 1)
        # Rank #1 was marked relevant out of K=3 -> Precision@3 = 1/3, Recall@3 = 1.0, RR = 1.0
        self.assertAlmostEqual(latest["precision_at_k"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(latest["recall_at_k"], 1.0, places=4)
        self.assertAlmostEqual(latest["reciprocal_rank"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
