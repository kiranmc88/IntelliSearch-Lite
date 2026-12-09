"""
TF-IDF Engine Module (Stage 4).

Builds a TF-IDF document-term matrix from Stage 3 preprocessed documents using
Scikit-learn's `TfidfVectorizer`, extracts vocabulary and term weights, and
transforms user queries into the same TF-IDF vector space.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.text_preprocessing import preprocess_text


class TFIDFEngineError(Exception):
    """Raised when TF-IDF indexing or query vectorization cannot proceed."""


def extract_document_tokens(doc: dict[str, Any]) -> list[str]:
    """
    Collect Stage 3 preprocessed tokens from a single document dictionary.

    Supports both:
    - Stage 3 document format containing `pages`, each with a `tokens` list.
    - Direct document dicts containing a top-level `tokens` list.
    """
    if not isinstance(doc, dict):
        return []

    if "pages" in doc and isinstance(doc["pages"], list):
        collected: list[str] = []
        for page in doc["pages"]:
            if isinstance(page, dict):
                page_tokens = page.get("tokens", [])
                if isinstance(page_tokens, list):
                    collected.extend(str(tok) for tok in page_tokens if str(tok).strip())
        return collected

    direct_tokens = doc.get("tokens", [])
    if isinstance(direct_tokens, list):
        return [str(tok) for tok in direct_tokens if str(tok).strip()]

    return []


def _disambiguate_display_names(filenames: list[str]) -> tuple[list[str], list[str]]:
    """
    Create unique display labels when duplicate filenames appear in the input batch.

    Preserves the original `filename` separately while ensuring table/matrix
    labels remain unambiguous.
    """
    counts: dict[str, int] = {}
    display_names: list[str] = []
    duplicates: list[str] = []

    for name in filenames:
        counts[name] = counts.get(name, 0) + 1
        if counts[name] == 1:
            display_names.append(name)
        else:
            if name not in duplicates:
                duplicates.append(name)
            display_names.append(f"{name} ({counts[name]})")

    return display_names, duplicates


def build_tfidf_index(preprocessed_documents: list[dict[str, Any]] | None) -> dict[str, Any]:
    """
    Build a TF-IDF index from Stage 3 preprocessed documents using `TfidfVectorizer`.

    Uses pre-tokenized Stage 3 output directly (`lowercase=False`, whitespace
    token pattern `r"\\S+"`) so preprocessing is not repeated and single-character
    alphanumeric tokens are preserved.

    Args:
        preprocessed_documents: List of preprocessed document dicts from Stage 3.

    Returns:
        Dictionary containing the fitted `vectorizer`, sparse `tfidf_matrix`,
        `vocabulary`, `vocabulary_map`, `documents` metadata, matrix dimensions,
        and informational lists for `empty_documents` and `duplicate_filenames`.

    Raises:
        TFIDFEngineError: If input is empty/invalid or all documents produce an
            empty vocabulary.
    """
    if not preprocessed_documents or not isinstance(preprocessed_documents, list):
        raise TFIDFEngineError(
            "No preprocessed documents available to build the TF-IDF index."
        )

    valid_docs = [doc for doc in preprocessed_documents if isinstance(doc, dict)]
    if not valid_docs:
        raise TFIDFEngineError("Input contains no valid document dictionaries.")

    raw_filenames = [str(doc.get("filename", f"document_{idx + 1}.pdf")) for idx, doc in enumerate(valid_docs)]
    display_names, duplicate_filenames = _disambiguate_display_names(raw_filenames)

    corpus_strings: list[str] = []
    documents_meta: list[dict[str, Any]] = []
    empty_documents: list[str] = []

    for idx, doc in enumerate(valid_docs):
        tokens = extract_document_tokens(doc)
        is_empty = len(tokens) == 0
        display_name = display_names[idx]

        if is_empty:
            empty_documents.append(display_name)

        corpus_strings.append(" ".join(tokens))
        documents_meta.append(
            {
                "doc_id": idx,
                "doc_uid": f"doc_{idx + 1}",
                "filename": raw_filenames[idx],
                "display_name": display_name,
                "total_pages": int(doc.get("total_pages", len(doc.get("pages", [])))),
                "token_count": len(tokens),
                "unique_token_count": len(set(tokens)),
                "is_empty": is_empty,
            }
        )

    if all(not text for text in corpus_strings):
        raise TFIDFEngineError(
            "Cannot build TF-IDF index: vocabulary is empty because no valid tokens were found."
        )

    # Disable lowercasing/re-tokenization because Stage 3 already normalized and stemmed tokens.
    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"\S+",
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(corpus_strings)
    except ValueError as exc:
        raise TFIDFEngineError(f"Cannot build TF-IDF index: {exc}") from exc
    except Exception as exc:
        raise TFIDFEngineError(f"Unexpected error building TF-IDF index: {exc}") from exc

    vocabulary = vectorizer.get_feature_names_out().tolist()
    if not vocabulary:
        raise TFIDFEngineError("Cannot build TF-IDF index: extracted vocabulary is empty.")

    num_documents, vocab_size = tfidf_matrix.shape

    return {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "vocabulary": vocabulary,
        "vocabulary_map": dict(vectorizer.vocabulary_),
        "documents": documents_meta,
        "num_documents": num_documents,
        "vocabulary_size": vocab_size,
        "matrix_shape": (num_documents, vocab_size),
        "empty_documents": empty_documents,
        "duplicate_filenames": duplicate_filenames,
    }


def _validate_index(tfidf_index: dict[str, Any] | None) -> None:
    """Ensure the provided TF-IDF index dictionary contains required fields."""
    if not isinstance(tfidf_index, dict):
        raise TFIDFEngineError("Invalid TF-IDF index: expected a dictionary.")
    required_keys = ("vectorizer", "tfidf_matrix", "vocabulary", "vocabulary_map", "documents")
    for key in required_keys:
        if key not in tfidf_index:
            raise TFIDFEngineError(f"Invalid TF-IDF index: missing '{key}'.")


def get_vocabulary(tfidf_index: dict[str, Any]) -> list[str]:
    """
    Return the sorted list of vocabulary terms from a built TF-IDF index.
    """
    _validate_index(tfidf_index)
    return list(tfidf_index["vocabulary"])


def get_document_term_matrix(
    tfidf_index: dict[str, Any],
    terms: list[str] | None = None,
    max_docs: int | None = 25,
    max_terms: int | None = 20,
) -> pd.DataFrame:
    """
    Generate a bounded pandas DataFrame preview of the document-term TF-IDF matrix.

    Slices the sparse matrix before converting to dense arrays so large
    corpora and vocabularies remain fast and memory-efficient.

    Args:
        tfidf_index: Index dictionary returned by `build_tfidf_index`.
        terms: Optional explicit list of vocabulary terms to include as columns.
        max_docs: Maximum number of document rows to include (`None` for all).
        max_terms: Maximum number of term columns when `terms` is None (`None` for all).

    Returns:
        A `pandas.DataFrame` indexed by document display name with term columns.
    """
    _validate_index(tfidf_index)

    matrix = tfidf_index["tfidf_matrix"]
    documents = tfidf_index["documents"]
    vocab_map = tfidf_index["vocabulary_map"]
    vocabulary = tfidf_index["vocabulary"]

    doc_limit = len(documents) if max_docs is None else min(max_docs, len(documents))
    row_labels = [documents[i]["display_name"] for i in range(doc_limit)]

    if terms is not None:
        selected_terms = [term for term in terms if term in vocab_map]
        if not selected_terms:
            return pd.DataFrame(index=row_labels)
        col_indices = [vocab_map[term] for term in selected_terms]
    else:
        term_limit = len(vocabulary) if max_terms is None else min(max_terms, len(vocabulary))
        col_indices = list(range(term_limit))
        selected_terms = [vocabulary[i] for i in col_indices]

    if doc_limit == 0 or not col_indices:
        return pd.DataFrame(index=row_labels, columns=selected_terms)

    # Slice the sparse matrix first so only the previewed subset is densified.
    sub_matrix = matrix[:doc_limit, col_indices].toarray()
    df = pd.DataFrame(
        np.round(sub_matrix, 4),
        index=row_labels,
        columns=selected_terms,
    )
    df.index.name = "Document"
    return df


def get_term_tfidf_scores(
    tfidf_index: dict[str, Any],
    top_n: int = 15,
    doc_id: int | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve the highest-weighted TF-IDF terms across the corpus or for one document.

    Operates directly on the sparse TF-IDF matrix for efficiency.

    Args:
        tfidf_index: Index dictionary returned by `build_tfidf_index`.
        top_n: Maximum number of top terms to return.
        doc_id: Optional 0-based document index. If omitted, aggregates across
            all indexed documents by mean TF-IDF weight.

    Returns:
        List of dictionaries sorted by descending TF-IDF score.
    """
    _validate_index(tfidf_index)
    if top_n <= 0:
        return []

    matrix = tfidf_index["tfidf_matrix"]
    vocabulary = tfidf_index["vocabulary"]
    documents = tfidf_index["documents"]

    if doc_id is not None:
        if doc_id < 0 or doc_id >= len(documents):
            raise TFIDFEngineError(f"Document ID {doc_id} is out of range.")

        row = matrix.getrow(doc_id)
        if row.nnz == 0:
            return []

        order = np.argsort(row.data)[::-1][:top_n]
        results: list[dict[str, Any]] = []
        for idx in order:
            term_idx = int(row.indices[idx])
            results.append(
                {
                    "term": vocabulary[term_idx],
                    "tfidf_score": round(float(row.data[idx]), 4),
                    "doc_id": doc_id,
                    "filename": documents[doc_id]["display_name"],
                }
            )
        return results

    # Corpus-wide aggregation using sparse column statistics.
    mean_scores = np.asarray(matrix.mean(axis=0)).ravel()
    max_scores = np.asarray(matrix.max(axis=0).toarray()).ravel()
    doc_freqs = np.asarray((matrix > 0).sum(axis=0)).ravel()

    non_zero_indices = np.where(mean_scores > 0)[0]
    if non_zero_indices.size == 0:
        return []

    sorted_indices = non_zero_indices[np.argsort(mean_scores[non_zero_indices])[::-1]][:top_n]

    corpus_results: list[dict[str, Any]] = []
    for term_idx in sorted_indices:
        corpus_results.append(
            {
                "term": vocabulary[int(term_idx)],
                "mean_tfidf": round(float(mean_scores[term_idx]), 4),
                "max_tfidf": round(float(max_scores[term_idx]), 4),
                "doc_frequency": int(doc_freqs[term_idx]),
            }
        )
    return corpus_results


def get_term_score_in_document(
    tfidf_index: dict[str, Any],
    term: str,
    doc_id: int,
) -> float:
    """
    Retrieve the exact TF-IDF score of a single term within a specific document.

    Returns 0.0 if the term is not in the vocabulary.
    """
    _validate_index(tfidf_index)
    documents = tfidf_index["documents"]
    if doc_id < 0 or doc_id >= len(documents):
        raise TFIDFEngineError(f"Document ID {doc_id} is out of range.")

    vocab_map = tfidf_index["vocabulary_map"]
    if term not in vocab_map:
        return 0.0

    col_idx = vocab_map[term]
    return float(tfidf_index["tfidf_matrix"][doc_id, col_idx])


def transform_query(
    tfidf_index: dict[str, Any],
    query: str | list[str] | None,
) -> dict[str, Any]:
    """
    Transform a user search query into the fitted TF-IDF vector space.

    When given a raw string query, reuses Stage 3 `preprocess_text` so query
    terms undergo identical lowercasing, cleaning, stop-word removal, and stemming.

    Args:
        tfidf_index: Index dictionary returned by `build_tfidf_index`.
        query: Raw query string or pre-tokenized list of terms.

    Returns:
        Dictionary containing:
        - `original_query`: str
        - `preprocessed_tokens`: list[str]
        - `query_vector`: sparse (1, vocab_size) TF-IDF matrix
        - `matched_terms`: list of `{"term": str, "tfidf_score": float}` sorted descending
        - `unmatched_terms`: list of unique query tokens absent from vocabulary
        - `non_zero_count`: int
        - `vector_norm`: float
    """
    _validate_index(tfidf_index)

    vectorizer: TfidfVectorizer = tfidf_index["vectorizer"]
    vocab_map: dict[str, int] = tfidf_index["vocabulary_map"]
    vocabulary: list[str] = tfidf_index["vocabulary"]

    if query is None:
        original_query = ""
        query_tokens: list[str] = []
    elif isinstance(query, str):
        original_query = query
        query_tokens = preprocess_text(query)
    elif isinstance(query, list):
        original_query = " ".join(str(t) for t in query)
        query_tokens = [str(t).strip() for t in query if str(t).strip()]
    else:
        raise TFIDFEngineError(
            f"Query must be a string or list of tokens, got {type(query).__name__}."
        )

    joined_query = " ".join(query_tokens)
    query_vector = vectorizer.transform([joined_query])

    matched_terms: list[dict[str, Any]] = []
    if query_vector.nnz > 0:
        order = np.argsort(query_vector.data)[::-1]
        for idx in order:
            term_idx = int(query_vector.indices[idx])
            matched_terms.append(
                {
                    "term": vocabulary[term_idx],
                    "tfidf_score": round(float(query_vector.data[idx]), 4),
                }
            )

    seen_unmatched: set[str] = set()
    unmatched_terms: list[str] = []
    for tok in query_tokens:
        if tok not in vocab_map and tok not in seen_unmatched:
            seen_unmatched.add(tok)
            unmatched_terms.append(tok)

    vector_norm = float(np.linalg.norm(query_vector.data)) if query_vector.nnz > 0 else 0.0

    return {
        "original_query": original_query,
        "preprocessed_tokens": query_tokens,
        "query_vector": query_vector,
        "matched_terms": matched_terms,
        "unmatched_terms": unmatched_terms,
        "non_zero_count": int(query_vector.nnz),
        "vector_norm": round(vector_norm, 4),
    }
