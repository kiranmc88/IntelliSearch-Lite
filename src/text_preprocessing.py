"""
Text Preprocessing Module (Stage 3).

Converts extracted PDF text into clean, normalized, stemmed tokens suitable
for downstream TF-IDF vectorization while preserving document and page metadata.
"""

from __future__ import annotations

import re
from typing import Any

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Precompiled regex patterns for fast, consistent text cleaning.
_NON_ALPHANUMERIC_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Minimal fallback English stopword list used only if NLTK's stopwords corpus
# is unavailable and cannot be downloaded (e.g., offline environment).
_FALLBACK_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "did", "do",
        "does", "doing", "down", "during", "each", "few", "for", "from",
        "further", "had", "has", "have", "having", "he", "her", "here", "hers",
        "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
        "is", "it", "its", "itself", "just", "me", "more", "most", "my",
        "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
        "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s",
        "same", "she", "should", "so", "some", "such", "t", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "you", "your",
        "yours", "yourself", "yourselves",
    }
)

_STEMMER = PorterStemmer()
_CACHED_STOPWORDS: frozenset[str] | None = None
_USING_FALLBACK_STOPWORDS: bool = False


class TextPreprocessingError(Exception):
    """Raised when an unrecoverable error occurs during text preprocessing."""


def get_english_stopwords(force_reload: bool = False) -> tuple[frozenset[str], bool]:
    """
    Load English stopwords from NLTK, downloading if missing, with a graceful fallback.

    Args:
        force_reload: If True, bypass the module cache and re-check NLTK data.

    Returns:
        A tuple of `(stopword_set, used_fallback)` where `used_fallback` is True
        when NLTK's `stopwords` corpus could not be loaded or downloaded.
    """
    global _CACHED_STOPWORDS, _USING_FALLBACK_STOPWORDS

    if _CACHED_STOPWORDS is not None and not force_reload:
        return _CACHED_STOPWORDS, _USING_FALLBACK_STOPWORDS

    try:
        # Check if NLTK stopwords corpus is already present locally.
        nltk.data.find("corpora/stopwords")
        loaded_words = frozenset(stopwords.words("english"))
        _CACHED_STOPWORDS = loaded_words
        _USING_FALLBACK_STOPWORDS = False
        return _CACHED_STOPWORDS, _USING_FALLBACK_STOPWORDS
    except LookupError:
        # Attempt a silent download if the corpus is missing.
        try:
            downloaded = nltk.download("stopwords", quiet=True)
            if downloaded:
                loaded_words = frozenset(stopwords.words("english"))
                _CACHED_STOPWORDS = loaded_words
                _USING_FALLBACK_STOPWORDS = False
                return _CACHED_STOPWORDS, _USING_FALLBACK_STOPWORDS
        except Exception:
            pass
    except Exception:
        pass

    # Graceful offline fallback so preprocessing never crashes on missing NLTK data.
    _CACHED_STOPWORDS = _FALLBACK_STOPWORDS
    _USING_FALLBACK_STOPWORDS = True
    return _CACHED_STOPWORDS, _USING_FALLBACK_STOPWORDS


def to_lowercase(text: str) -> str:
    """Operation A: Convert all characters in `text` to lowercase."""
    return text.lower()


def clean_text(text: str) -> str:
    """
    Operation B: Remove punctuation/special characters and normalize whitespace.

    Replaces non-alphanumeric characters with spaces so compound terms like
    `TF-IDF` become separate meaningful tokens (`tf`, `idf`) rather than merging.
    """
    without_specials = _NON_ALPHANUMERIC_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", without_specials).strip()


def tokenize_text(text: str) -> list[str]:
    """
    Operation C: Split cleaned text into individual non-empty tokens.
    """
    if not text:
        return []
    return [token for token in text.split(" ") if token]


def remove_stopwords(
    tokens: list[str],
    stop_words: frozenset[str] | None = None,
) -> list[str]:
    """
    Operation D: Remove common English stop words from a token list.
    """
    if not tokens:
        return []
    active_stopwords = stop_words if stop_words is not None else get_english_stopwords()[0]
    return [token for token in tokens if token not in active_stopwords]


def stem_tokens(tokens: list[str], stemmer: PorterStemmer | None = None) -> list[str]:
    """
    Operation E: Apply NLTK PorterStemmer to each token.
    """
    if not tokens:
        return []
    active_stemmer = stemmer if stemmer is not None else _STEMMER
    return [active_stemmer.stem(token) for token in tokens]


def calculate_word_reduction(original_word_count: int, processed_token_count: int) -> float:
    """
    Calculate percentage word reduction after preprocessing.

    Returns 0.0 when `original_word_count` is 0 or when token splitting causes
    the processed count to meet or exceed the original whitespace word count.
    """
    if original_word_count <= 0:
        return 0.0
    reduction = ((original_word_count - processed_token_count) / original_word_count) * 100.0
    return round(max(0.0, reduction), 2)


def count_original_words(text: str) -> int:
    """Count whitespace-delimited words in the original extracted text."""
    if not isinstance(text, str) or not text.strip():
        return 0
    return len(text.split())


def preprocess_text(text: str | None) -> list[str]:
    """
    Run the complete Stage 3 text preprocessing pipeline on a single text string.

    Pipeline steps:
    1. Lowercase conversion
    2. Text cleaning (remove punctuation/special characters, normalize whitespace)
    3. Tokenization (split into non-empty alphanumeric tokens)
    4. Stop-word removal (using NLTK English stopwords with graceful fallback)
    5. Stemming (using NLTK PorterStemmer)

    Args:
        text: Raw input text to preprocess. Empty or None inputs return `[]`.

    Returns:
        A list of clean, stemmed string tokens.

    Raises:
        TextPreprocessingError: If `text` is a non-string non-None value or an
            unexpected error occurs during processing.
    """
    if text is None:
        return []

    if not isinstance(text, str):
        raise TextPreprocessingError(
            f"Expected string input for preprocessing, got {type(text).__name__}."
        )

    if not text.strip():
        return []

    try:
        # A. Lowercase conversion
        lowercased = to_lowercase(text)

        # B. Text cleaning (preserve meaningful alphanumeric terms, normalize whitespace)
        cleaned = clean_text(lowercased)
        if not cleaned:
            return []

        # C. Tokenization (ignore empty tokens)
        tokens = tokenize_text(cleaned)

        # D. Stop-word removal
        filtered_tokens = remove_stopwords(tokens)

        # E. Stemming
        stemmed_tokens = stem_tokens(filtered_tokens)
        return stemmed_tokens
    except TextPreprocessingError:
        raise
    except Exception as exc:
        raise TextPreprocessingError(f"Unexpected error during text preprocessing: {exc}") from exc


def preprocess_documents(extracted_documents: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """
    Preprocess all pages across a list of extracted PDF documents.

    Preserves each document's original filename, page numbers, and original
    extracted text while attaching preprocessed tokens and word-count metrics.
    Handles pages without extractable text and unexpected per-page errors
    gracefully without halting the remaining documents or pages.

    Args:
        extracted_documents: Output `documents` list from Stage 2 PDF extraction.

    Returns:
        A new list of preprocessed document dictionaries with structure:
        {
            "filename": str,
            "total_pages": int,
            "empty_pages": list[int],
            "original_word_count": int,
            "processed_token_count": int,
            "word_reduction_percentage": float,
            "used_fallback_stopwords": bool,
            "errors": list[dict[str, Any]],
            "pages": [
                {
                    "page_number": int,
                    "text": str,
                    "tokens": list[str],
                    "original_word_count": int,
                    "processed_token_count": int,
                    "word_reduction_percentage": float,
                    "has_text": bool,
                    "error": str | None,
                },
                ...
            ],
        }
    """
    if not extracted_documents:
        return []

    _, used_fallback_stopwords = get_english_stopwords()
    preprocessed_docs: list[dict[str, Any]] = []

    for doc in extracted_documents:
        if not isinstance(doc, dict):
            continue

        filename = str(doc.get("filename", "unknown.pdf"))
        raw_pages = doc.get("pages", []) or []
        empty_pages = list(doc.get("empty_pages", []))

        processed_pages: list[dict[str, Any]] = []
        doc_errors: list[dict[str, Any]] = []
        doc_original_words = 0
        doc_processed_tokens = 0

        for idx, page in enumerate(raw_pages, start=1):
            if not isinstance(page, dict):
                page_number = idx
                original_text = ""
            else:
                page_number = int(page.get("page_number", idx))
                raw_text = page.get("text", "")
                original_text = raw_text if isinstance(raw_text, str) else ""

            orig_count = count_original_words(original_text)
            has_text = bool(original_text.strip())
            page_error: str | None = None

            if not has_text:
                tokens: list[str] = []
            else:
                try:
                    tokens = preprocess_text(original_text)
                except TextPreprocessingError as exc:
                    tokens = []
                    page_error = str(exc)
                    doc_errors.append(
                        {"page_number": page_number, "error": page_error}
                    )
                except Exception as exc:
                    tokens = []
                    page_error = f"Unexpected error on page {page_number}: {exc}"
                    doc_errors.append(
                        {"page_number": page_number, "error": page_error}
                    )

            proc_count = len(tokens)
            reduction_pct = calculate_word_reduction(orig_count, proc_count)

            doc_original_words += orig_count
            doc_processed_tokens += proc_count

            processed_pages.append(
                {
                    "page_number": page_number,
                    "text": original_text,
                    "tokens": tokens,
                    "original_word_count": orig_count,
                    "processed_token_count": proc_count,
                    "word_reduction_percentage": reduction_pct,
                    "has_text": has_text,
                    "error": page_error,
                }
            )

        total_pages = int(doc.get("total_pages", len(processed_pages)))
        doc_reduction = calculate_word_reduction(doc_original_words, doc_processed_tokens)

        preprocessed_docs.append(
            {
                "filename": filename,
                "total_pages": total_pages,
                "empty_pages": empty_pages,
                "original_word_count": doc_original_words,
                "processed_token_count": doc_processed_tokens,
                "word_reduction_percentage": doc_reduction,
                "used_fallback_stopwords": used_fallback_stopwords,
                "errors": doc_errors,
                "pages": processed_pages,
            }
        )

    return preprocessed_docs
