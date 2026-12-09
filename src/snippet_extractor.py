"""
Snippet Extraction Module (Stage 6).

Extracts query-relevant text snippets directly from Stage 2 extracted PDF page
text, matching terms via Stage 3 preprocessing while preserving original wording,
document identifiers, filenames, and 1-indexed page numbers.
"""

from __future__ import annotations

import re
from typing import Any

from src.text_preprocessing import preprocess_text

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_SPAN_RE = re.compile(r"[A-Za-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


class SnippetExtractionError(Exception):
    """Raised when snippet extraction receives invalid configuration or input."""


def _disambiguate_display_names(filenames: list[str]) -> list[str]:
    """Generate unique display names when duplicate filenames exist in a batch."""
    counts: dict[str, int] = {}
    display_names: list[str] = []
    for name in filenames:
        counts[name] = counts.get(name, 0) + 1
        if counts[name] == 1:
            display_names.append(name)
        else:
            display_names.append(f"{name} ({counts[name]})")
    return display_names


def split_into_sentences(text: str) -> list[str]:
    """
    Split original page text into clean sentence/line segments while preserving
    original capitalization and punctuation.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    raw_segments = _SENTENCE_SPLIT_RE.split(text.strip())
    sentences: list[str] = []
    for segment in raw_segments:
        normalized = _WHITESPACE_RE.sub(" ", segment).strip()
        if normalized:
            sentences.append(normalized)
    return sentences


def truncate_snippet_around_matches(
    text: str,
    match_spans: list[tuple[int, int]],
    max_length: int,
) -> str:
    """
    Bound `text` to at most `max_length` characters, centering around the first
    matched query term when truncation is necessary.
    """
    if max_length <= 0:
        raise SnippetExtractionError("`max_snippet_length` must be a positive integer.")

    if len(text) <= max_length:
        return text

    if max_length <= 6:
        return text[:max_length]

    # Choose an anchor around the first matched span so the query term remains visible.
    anchor_start = match_spans[0][0] if match_spans else 0
    anchor_end = match_spans[0][1] if match_spans else 0
    anchor_mid = (anchor_start + anchor_end) // 2

    # Reserve room for optional leading/trailing ellipses.
    half_window = (max_length - 6) // 2
    start = max(0, anchor_mid - half_window)
    end = start + (max_length - 6)

    if end > len(text):
        end = len(text)
        start = max(0, end - (max_length - 6))

    # Snap start/end to word boundaries when possible without exceeding max_length.
    if start > 0:
        next_space = text.find(" ", start, anchor_start + 1)
        if next_space != -1 and next_space + 1 < end:
            start = next_space + 1

    if end < len(text):
        prev_space = text.rfind(" ", anchor_end, end)
        if prev_space != -1 and prev_space > start:
            end = prev_space

    snippet = text[start:end].strip()
    if not snippet:
        snippet = text[start : start + max_length - 3].strip()

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    result = f"{prefix}{snippet}{suffix}"

    # Final hard safety bound to guarantee len(result) <= max_length.
    if len(result) > max_length:
        if suffix:
            result = result[: max_length - 3].rstrip() + "..."
        else:
            result = result[:max_length].rstrip()

    return result


def _score_sentence_against_query(
    sentence: str,
    query_stems: list[str],
    stem_cache: dict[str, list[str]],
) -> tuple[list[str], list[tuple[int, int]], float]:
    """
    Match `sentence` against preprocessed `query_stems` and compute a snippet
    relevance score in `(0.0, 1.0]`.

    Returns:
        `(matched_stems, match_spans, relevance_score)`
    """
    query_stem_set = set(query_stems)
    matched_stems_ordered: list[str] = []
    seen_stems: set[str] = set()
    match_spans: list[tuple[int, int]] = []
    total_hits = 0

    for match in _WORD_SPAN_RE.finditer(sentence):
        word = match.group(0)
        word_key = word.lower()

        if word_key not in stem_cache:
            stem_cache[word_key] = preprocess_text(word)

        word_stems = stem_cache[word_key]
        for stem in word_stems:
            if stem in query_stem_set:
                total_hits += 1
                match_spans.append((match.start(), match.end()))
                if stem not in seen_stems:
                    seen_stems.add(stem)
                    matched_stems_ordered.append(stem)

    if not matched_stems_ordered:
        return [], [], 0.0

    # Weight unique matched query terms heavily (0.8) and term density secondarily (0.2).
    unique_coverage = len(matched_stems_ordered) / len(query_stems)
    density_bonus = min(total_hits / (len(query_stems) * 3.0), 1.0)
    relevance_score = round((0.8 * unique_coverage) + (0.2 * density_bonus), 4)

    return matched_stems_ordered, match_spans, relevance_score


def extract_snippets_from_document(
    document: dict[str, Any],
    query: str | list[str] | None,
    doc_id: int = 0,
    doc_uid: str | None = None,
    display_name: str | None = None,
    max_snippets: int = 3,
    max_snippet_length: int = 240,
) -> list[dict[str, Any]]:
    """
    Extract query-relevant snippets from a single Stage 2 extracted PDF document.

    Iterates page-by-page over `document["pages"]` so every snippet preserves
    the exact 1-indexed `page_number` where its text was found. Empty or missing
    pages never produce snippets.
    """
    if max_snippets <= 0:
        raise SnippetExtractionError("`max_snippets` must be a positive integer.")
    if max_snippet_length <= 0:
        raise SnippetExtractionError("`max_snippet_length` must be a positive integer.")

    if not isinstance(document, dict):
        raise SnippetExtractionError("Expected a document dictionary.")

    # Preprocess query with the exact Stage 3 pipeline.
    if query is None:
        query_stems: list[str] = []
    elif isinstance(query, str):
        query_stems = list(dict.fromkeys(preprocess_text(query)))
    elif isinstance(query, list):
        query_stems = list(
            dict.fromkeys(
                tok
                for item in query
                for tok in preprocess_text(str(item))
            )
        )
    else:
        raise SnippetExtractionError(
            f"Query must be a string or list of terms, got {type(query).__name__}."
        )

    if not query_stems:
        return []

    pages = document.get("pages")
    if not isinstance(pages, list) or not pages:
        return []

    filename = str(document.get("filename", f"document_{doc_id + 1}.pdf"))
    resolved_uid = doc_uid or f"doc_{doc_id + 1}"
    resolved_display_name = display_name or filename

    stem_cache: dict[str, list[str]] = {}
    candidates: list[dict[str, Any]] = []

    for page_idx, page in enumerate(pages, start=1):
        if not isinstance(page, dict):
            continue

        raw_page_num = page.get("page_number", page_idx)
        try:
            page_number = int(raw_page_num)
        except (TypeError, ValueError):
            page_number = page_idx

        if page_number < 1:
            page_number = page_idx

        page_text = page.get("text")
        if not isinstance(page_text, str) or not page_text.strip():
            # Empty or missing page text never produces snippets.
            continue

        sentences = split_into_sentences(page_text)
        for sentence_idx, sentence in enumerate(sentences):
            matched_terms, match_spans, score = _score_sentence_against_query(
                sentence, query_stems, stem_cache
            )
            if not matched_terms:
                continue

            snippet_text = truncate_snippet_around_matches(
                sentence, match_spans, max_snippet_length
            )
            candidates.append(
                {
                    "doc_id": doc_id,
                    "doc_uid": resolved_uid,
                    "filename": filename,
                    "display_name": resolved_display_name,
                    "page_number": page_number,
                    "snippet_text": snippet_text,
                    "matched_terms": matched_terms,
                    "relevance_score": score,
                    "_order": (page_number, sentence_idx),
                }
            )

    # Rank snippets descending by relevance score; break ties by earliest page/sentence.
    candidates.sort(key=lambda item: (-item["relevance_score"], item["_order"]))

    # Deduplicate snippets within this document by normalized snippet text.
    unique_snippets: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for candidate in candidates:
        norm_key = _WHITESPACE_RE.sub(" ", candidate["snippet_text"].lower()).strip()
        if norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)
        candidate.pop("_order", None)
        unique_snippets.append(candidate)
        if len(unique_snippets) >= max_snippets:
            break

    return unique_snippets


def extract_snippets_for_documents(
    extracted_documents: list[dict[str, Any]] | None,
    query: str | list[str] | None,
    doc_metadata: list[dict[str, Any]] | None = None,
    max_snippets_per_doc: int = 3,
    max_snippet_length: int = 240,
) -> list[dict[str, Any]]:
    """
    Extract query-relevant snippets across multiple Stage 2 extracted PDF documents.

    Returns a flat list of snippet dictionaries preserving `doc_id`, `doc_uid`,
    `filename`, `display_name`, `page_number`, `snippet_text`, `matched_terms`,
    and `relevance_score`.
    """
    if not extracted_documents or not isinstance(extracted_documents, list):
        return []

    raw_filenames = [
        str(doc.get("filename", f"document_{idx + 1}.pdf"))
        if isinstance(doc, dict)
        else f"document_{idx + 1}.pdf"
        for idx, doc in enumerate(extracted_documents)
    ]
    default_display_names = _disambiguate_display_names(raw_filenames)

    all_snippets: list[dict[str, Any]] = []
    for idx, doc in enumerate(extracted_documents):
        if not isinstance(doc, dict):
            continue

        meta = (
            doc_metadata[idx]
            if doc_metadata and idx < len(doc_metadata) and isinstance(doc_metadata[idx], dict)
            else {}
        )
        doc_id = int(meta.get("doc_id", idx))
        doc_uid = str(meta.get("doc_uid", f"doc_{doc_id + 1}"))
        display_name = str(meta.get("display_name", default_display_names[idx]))

        doc_snippets = extract_snippets_from_document(
            document=doc,
            query=query,
            doc_id=doc_id,
            doc_uid=doc_uid,
            display_name=display_name,
            max_snippets=max_snippets_per_doc,
            max_snippet_length=max_snippet_length,
        )
        all_snippets.extend(doc_snippets)

    return all_snippets


def attach_snippets_to_ranking(
    ranked_results: list[dict[str, Any]] | None,
    extracted_documents: list[dict[str, Any]] | None,
    query: str | list[str] | None,
    max_snippets_per_doc: int = 3,
    max_snippet_length: int = 240,
) -> list[dict[str, Any]]:
    """
    Attach page-referenced snippets to Stage 5 ranked document results without
    altering Stage 5 cosine similarity scores or document rank ordering.
    """
    if not ranked_results or not extracted_documents:
        return []

    enriched_results: list[dict[str, Any]] = []
    for ranked_doc in ranked_results:
        doc_id = int(ranked_doc.get("doc_id", -1))
        similarity_score = float(ranked_doc.get("similarity_score", 0.0))

        snippets: list[dict[str, Any]] = []
        if 0 <= doc_id < len(extracted_documents) and similarity_score > 0.0:
            raw_doc = extracted_documents[doc_id]
            if isinstance(raw_doc, dict):
                snippets = extract_snippets_from_document(
                    document=raw_doc,
                    query=query,
                    doc_id=doc_id,
                    doc_uid=str(ranked_doc.get("doc_uid", f"doc_{doc_id + 1}")),
                    display_name=str(
                        ranked_doc.get(
                            "display_name",
                            raw_doc.get("filename", f"document_{doc_id + 1}.pdf"),
                        )
                    ),
                    max_snippets=max_snippets_per_doc,
                    max_snippet_length=max_snippet_length,
                )

        enriched_entry = dict(ranked_doc)
        enriched_entry["snippets"] = snippets
        enriched_results.append(enriched_entry)

    return enriched_results
