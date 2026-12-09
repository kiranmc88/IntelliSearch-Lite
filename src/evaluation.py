"""
Information Retrieval Evaluation Module (Stage 7).

Implements standard IR evaluation metrics computed strictly from manually
provided relevance judgments:
- Precision@K
- Recall@K
- Reciprocal Rank (RR)
- Mean Reciprocal Rank (MRR)
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


class EvaluationError(Exception):
    """Raised when evaluation inputs or parameters (such as K) are invalid."""


def _validate_k(k: Any) -> int:
    """Validate that `k` is a positive integer (rejecting booleans and <= 0)."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise EvaluationError(f"`k` must be a positive integer, got {k!r}.")
    return k


def _deduplicate_preserving_order(items: Iterable[Any] | None) -> list[Any]:
    """Convert an iterable of document identifiers into a deduplicated ordered list."""
    if items is None:
        return []
    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
        raise EvaluationError(
            f"Expected an iterable of document identifiers, got {type(items).__name__}."
        )
    return list(dict.fromkeys(items))


def _to_relevant_set(relevant: Iterable[Any] | None) -> set[Any]:
    """Convert an iterable of relevant document identifiers into a set."""
    if relevant is None:
        return set()
    if isinstance(relevant, (str, bytes)) or not isinstance(relevant, Iterable):
        raise EvaluationError(
            f"Expected an iterable of relevant document identifiers, got {type(relevant).__name__}."
        )
    return set(relevant)


def precision_at_k(
    retrieved: Iterable[Any] | None,
    relevant: Iterable[Any] | None,
    k: int,
) -> float:
    """
    Calculate Precision@K: (number of relevant documents in top K) / K.

    Duplicate identifiers in `retrieved` are deduplicated while preserving rank
    order so a repeated ID cannot inflate precision.
    """
    valid_k = _validate_k(k)
    unique_retrieved = _deduplicate_preserving_order(retrieved)
    relevant_set = _to_relevant_set(relevant)

    if not unique_retrieved or not relevant_set:
        return 0.0

    top_k_docs = unique_retrieved[:valid_k]
    hits = sum(1 for doc_id in top_k_docs if doc_id in relevant_set)
    return hits / valid_k


def recall_at_k(
    retrieved: Iterable[Any] | None,
    relevant: Iterable[Any] | None,
    k: int,
) -> float:
    """
    Calculate Recall@K: (number of relevant documents in top K) / total relevant documents.

    Returns 0.0 safely when either `retrieved` or `relevant` is empty.
    """
    valid_k = _validate_k(k)
    unique_retrieved = _deduplicate_preserving_order(retrieved)
    relevant_set = _to_relevant_set(relevant)

    if not unique_retrieved or not relevant_set:
        return 0.0

    top_k_docs = unique_retrieved[:valid_k]
    hits = sum(1 for doc_id in top_k_docs if doc_id in relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank(
    retrieved: Iterable[Any] | None,
    relevant: Iterable[Any] | None,
) -> float:
    """
    Calculate Reciprocal Rank: 1 / rank of the first relevant document (1-indexed).

    Returns 0.0 when no relevant document appears in `retrieved` or when either
    collection is empty.
    """
    unique_retrieved = _deduplicate_preserving_order(retrieved)
    relevant_set = _to_relevant_set(relevant)

    if not unique_retrieved or not relevant_set:
        return 0.0

    for rank, doc_id in enumerate(unique_retrieved, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(query_results: Iterable[Any] | None) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR) across multiple evaluated queries.

    Each item in `query_results` may be:
    - A `(retrieved, relevant)` 2-tuple.
    - A dict with `"retrieved"` and `"relevant"` keys.
    - A dict with a precomputed `"reciprocal_rank"` numeric value.
    """
    if query_results is None:
        return 0.0
    if isinstance(query_results, (str, bytes, dict)) or not isinstance(query_results, Iterable):
        raise EvaluationError(
            "Expected `query_results` to be a list or iterable of query evaluation entries."
        )

    rr_scores: list[float] = []
    for entry in query_results:
        if isinstance(entry, tuple) and len(entry) == 2:
            retrieved_ids, relevant_ids = entry
            rr_scores.append(reciprocal_rank(retrieved_ids, relevant_ids))
        elif isinstance(entry, dict):
            if "retrieved" in entry and "relevant" in entry:
                rr_scores.append(reciprocal_rank(entry["retrieved"], entry["relevant"]))
            elif "reciprocal_rank" in entry:
                rr_val = float(entry["reciprocal_rank"])
                if rr_val < 0.0 or rr_val > 1.0:
                    raise EvaluationError("Precomputed `reciprocal_rank` must be in [0.0, 1.0].")
                rr_scores.append(rr_val)
            else:
                raise EvaluationError(
                    "Dictionary entry must contain ('retrieved', 'relevant') or 'reciprocal_rank'."
                )
        else:
            raise EvaluationError(
                "Each entry in `query_results` must be a (retrieved, relevant) tuple or dict."
            )

    if not rr_scores:
        return 0.0

    return sum(rr_scores) / len(rr_scores)


def evaluate_search_results(
    retrieved: Iterable[Any] | None,
    relevant: Iterable[Any] | None,
    k: int,
) -> dict[str, Any]:
    """
    Compute Precision@K, Recall@K, Reciprocal Rank, and supporting counts for one query.
    """
    valid_k = _validate_k(k)
    unique_retrieved = _deduplicate_preserving_order(retrieved)
    relevant_set = _to_relevant_set(relevant)

    top_k_docs = unique_retrieved[:valid_k]
    hits_at_k = sum(1 for doc_id in top_k_docs if doc_id in relevant_set)

    first_relevant_rank: int | None = None
    for rank, doc_id in enumerate(unique_retrieved, start=1):
        if doc_id in relevant_set:
            first_relevant_rank = rank
            break

    return {
        "k": valid_k,
        "precision_at_k": precision_at_k(unique_retrieved, relevant_set, valid_k),
        "recall_at_k": recall_at_k(unique_retrieved, relevant_set, valid_k),
        "reciprocal_rank": reciprocal_rank(unique_retrieved, relevant_set),
        "hits_at_k": hits_at_k,
        "first_relevant_rank": first_relevant_rank,
        "total_retrieved": len(unique_retrieved),
        "total_relevant": len(relevant_set),
    }
