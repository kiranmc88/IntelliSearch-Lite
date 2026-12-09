"""
Cosine Similarity and Document Ranking Module (Stage 5).

Computes cosine similarity between a vectorized user search query and the
Stage 4 TF-IDF document-term matrix using Scikit-learn, returning ranked
documents with preserved identifiers, filenames, and query match diagnostics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.tfidf_engine import TFIDFEngineError, transform_query


class RankingError(Exception):
    """Raised when document ranking cannot proceed due to invalid index or query input."""


def _validate_tfidf_index(tfidf_index: dict[str, Any] | None) -> None:
    """Validate that `tfidf_index` has all required Stage 4 components and consistent shapes."""
    if not isinstance(tfidf_index, dict):
        raise RankingError("Invalid TF-IDF index: expected a dictionary.")

    required_keys = (
        "vectorizer",
        "tfidf_matrix",
        "vocabulary",
        "vocabulary_map",
        "documents",
    )
    for key in required_keys:
        if key not in tfidf_index:
            raise RankingError(f"Invalid TF-IDF index: missing required key '{key}'.")

    documents = tfidf_index["documents"]
    matrix = tfidf_index["tfidf_matrix"]

    if not isinstance(documents, list) or len(documents) == 0:
        raise RankingError("Invalid TF-IDF index: no indexed documents found.")

    if not hasattr(matrix, "shape") or len(matrix.shape) != 2:
        raise RankingError("Invalid TF-IDF index: 'tfidf_matrix' must be a 2D matrix.")

    if matrix.shape[0] != len(documents):
        raise RankingError(
            "Invalid TF-IDF index: number of matrix rows does not match document metadata."
        )

    if matrix.shape[1] == 0:
        raise RankingError("Invalid TF-IDF index: vocabulary dimension is 0.")


def compute_cosine_similarity(query_vector: Any, tfidf_matrix: Any) -> np.ndarray:
    """
    Compute cosine similarity between a single query vector and all document vectors.

    Uses `sklearn.metrics.pairwise.cosine_similarity` and safely handles zero
    vectors (returning 0.0 without NaNs) as well as floating-point precision
    clipping to `[0.0, 1.0]`.

    Args:
        query_vector: Sparse/dense `(1, n_features)` query TF-IDF vector.
        tfidf_matrix: Sparse/dense `(n_docs, n_features)` document-term matrix.

    Returns:
        1D NumPy float array of shape `(n_docs,)` containing cosine similarity scores.
    """
    try:
        scores = cosine_similarity(query_vector, tfidf_matrix).ravel()
    except Exception as exc:
        raise RankingError(f"Failed to compute cosine similarity: {exc}") from exc

    # Guard against NaN and tiny floating-point overshoots outside [0.0, 1.0].
    scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(scores, 0.0, 1.0)


def rank_documents(
    tfidf_index: dict[str, Any],
    query: str | list[str] | None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """
    Rank all indexed PDF documents in descending order of cosine similarity to `query`.

    Reuses `transform_query` from `src.tfidf_engine` so the query goes through
    Stage 3 preprocessing and the fitted Stage 4 `TfidfVectorizer`.

    Args:
        tfidf_index: Index dictionary produced by `build_tfidf_index`.
        query: Raw search query string (or pre-tokenized list of terms).
        top_k: Optional limit on the number of ranked documents returned.

    Returns:
        Structured dictionary containing query vectorization diagnostics and
        the ranked document list:
        - `query`: str
        - `preprocessed_tokens`: list[str]
        - `matched_terms`: list[dict]
        - `unmatched_terms`: list[str]
        - `non_zero_count`: int
        - `vector_norm`: float
        - `total_documents`: int
        - `relevant_count`: int (documents with `similarity_score > 0`)
        - `has_relevant_results`: bool
        - `results`: list of dicts with `rank`, `doc_id`, `doc_uid`, `filename`,
          `display_name`, `similarity_score`, `total_pages`, `token_count`, `is_empty`
    """
    _validate_tfidf_index(tfidf_index)

    if top_k is not None and (not isinstance(top_k, int) or top_k <= 0):
        raise RankingError("`top_k` must be a positive integer when provided.")

    try:
        query_info = transform_query(tfidf_index, query)
    except TFIDFEngineError as exc:
        raise RankingError(str(exc)) from exc

    query_vector = query_info["query_vector"]
    tfidf_matrix = tfidf_index["tfidf_matrix"]
    documents = tfidf_index["documents"]

    if query_info["non_zero_count"] == 0:
        # Zero query vector always has 0.0 similarity with every document.
        similarity_scores = np.zeros(len(documents), dtype=float)
    else:
        similarity_scores = compute_cosine_similarity(query_vector, tfidf_matrix)

    # Sort descending by similarity score; break ties deterministically by doc_id ascending.
    scored_entries: list[tuple[float, int, dict[str, Any]]] = []
    for idx, doc_meta in enumerate(documents):
        score = float(similarity_scores[idx])
        doc_id = int(doc_meta.get("doc_id", idx))
        scored_entries.append((score, doc_id, doc_meta))

    scored_entries.sort(key=lambda item: (-item[0], item[1]))

    if top_k is not None:
        scored_entries = scored_entries[:top_k]

    ranked_results: list[dict[str, Any]] = []
    for rank_num, (score, doc_id, doc_meta) in enumerate(scored_entries, start=1):
        ranked_results.append(
            {
                "rank": rank_num,
                "doc_id": doc_id,
                "doc_uid": str(doc_meta.get("doc_uid", f"doc_{doc_id + 1}")),
                "filename": str(doc_meta.get("filename", f"document_{doc_id + 1}.pdf")),
                "display_name": str(
                    doc_meta.get(
                        "display_name",
                        doc_meta.get("filename", f"document_{doc_id + 1}.pdf"),
                    )
                ),
                "similarity_score": round(score, 6),
                "total_pages": int(doc_meta.get("total_pages", 0)),
                "token_count": int(doc_meta.get("token_count", 0)),
                "is_empty": bool(doc_meta.get("is_empty", False)),
            }
        )

    relevant_count = sum(1 for item in ranked_results if item["similarity_score"] > 0.0)

    return {
        "query": query_info["original_query"],
        "preprocessed_tokens": query_info["preprocessed_tokens"],
        "matched_terms": query_info["matched_terms"],
        "unmatched_terms": query_info["unmatched_terms"],
        "non_zero_count": query_info["non_zero_count"],
        "vector_norm": query_info["vector_norm"],
        "total_documents": len(documents),
        "relevant_count": relevant_count,
        "has_relevant_results": relevant_count > 0,
        "results": ranked_results,
    }


def results_to_dataframe(ranking_output: dict[str, Any] | list[dict[str, Any]]) -> pd.DataFrame:
    """
    Convert ranked document results into a formatted `pandas.DataFrame` for display.
    """
    if isinstance(ranking_output, dict):
        rows = ranking_output.get("results", [])
    elif isinstance(ranking_output, list):
        rows = ranking_output
    else:
        raise RankingError("Expected a ranking dictionary or list of result dictionaries.")

    if not rows:
        return pd.DataFrame(
            columns=["Rank", "Document", "Filename", "Doc UID", "Similarity Score"]
        )

    df_rows = [
        {
            "Rank": row["rank"],
            "Document": row["display_name"],
            "Filename": row["filename"],
            "Doc UID": row["doc_uid"],
            "Similarity Score": round(float(row["similarity_score"]), 4),
        }
        for row in rows
    ]
    return pd.DataFrame(df_rows)
