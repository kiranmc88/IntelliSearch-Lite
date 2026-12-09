"""
IntelliSearch Lite - Final Application Entry Point (Stage 8).

PDF-Based Information Retrieval System using TF-IDF, Cosine Similarity,
Snippet Extraction with Page References, Search Refinement, and IR Evaluation.
"""

from datetime import datetime
import re
from typing import Any

import pandas as pd
import streamlit as st

from src.evaluation import (
    EvaluationError,
    evaluate_search_results,
    mean_reciprocal_rank,
)
from src.pdf_extractor import extract_multiple_pdfs
from src.ranking import (
    RankingError,
    rank_documents,
    results_to_dataframe,
)
from src.snippet_extractor import (
    SnippetExtractionError,
    attach_snippets_to_ranking,
)
from src.text_preprocessing import (
    calculate_word_reduction,
    preprocess_documents,
    preprocess_text,
)
from src.tfidf_engine import (
    TFIDFEngineError,
    build_tfidf_index,
    get_document_term_matrix,
    get_term_tfidf_scores,
    get_vocabulary,
    transform_query,
)

# Display pagination and preview limits so large documents never render all content at once.
PAGES_PER_BATCH = 5
MAX_PREVIEW_CHARS = 1500
MAX_PREVIEW_TOKENS = 150
MAX_MATRIX_DOCS = 20
MAX_MATRIX_TERMS = 15
MAX_SEARCH_HISTORY = 25

_SNIPPET_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _escape_markdown_segment(segment: str) -> str:
    """Escape Markdown-sensitive characters outside highlighted tokens for safe rendering."""
    return (
        segment.replace("\\", "\\\\")
        .replace("$", "\\$")
        .replace("*", "\\*")
        .replace("_", "\\_")
        .replace("`", "\\`")
    )


def highlight_snippet_markdown(snippet_text: str, matched_terms: list[str]) -> str:
    """
    Safely highlight matched query terms in `snippet_text` using Markdown bolding.

    Preserves the original snippet text and avoids unsafe HTML injection.
    """
    if not snippet_text or not matched_terms:
        return _escape_markdown_segment(snippet_text or "")

    matched_set = set(matched_terms)
    stem_cache: dict[str, list[str]] = {}
    parts: list[str] = []
    last_end = 0

    for match in _SNIPPET_TOKEN_RE.finditer(snippet_text):
        if match.start() > last_end:
            parts.append(_escape_markdown_segment(snippet_text[last_end : match.start()]))

        word = match.group(0)
        word_key = word.lower()
        if word_key not in stem_cache:
            stem_cache[word_key] = preprocess_text(word)

        if any(stem in matched_set for stem in stem_cache[word_key]):
            parts.append(f"**{word}**")
        else:
            parts.append(word)

        last_end = match.end()

    if last_end < len(snippet_text):
        parts.append(_escape_markdown_segment(snippet_text[last_end:]))

    return "".join(parts)


def filter_ranked_results(
    results: list[dict[str, Any]],
    top_k: int,
    min_similarity: float,
) -> tuple[list[dict[str, Any]], int]:
    """
    Filter ranked results by minimum similarity threshold and slice to Top-K,
    preserving the original ranking order.

    Returns:
        `(filtered_results, threshold_filtered_count)`
    """
    if not results:
        return [], 0

    threshold_passed = [
        doc for doc in results if float(doc.get("similarity_score", 0.0)) >= min_similarity
    ]
    threshold_filtered_count = len(results) - len(threshold_passed)
    bounded_k = max(1, min(top_k, len(results)))
    return threshold_passed[:bounded_k], threshold_filtered_count


def configure_page() -> None:
    """Configure Streamlit page metadata and layout."""
    st.set_page_config(
        page_title="IntelliSearch Lite",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def initialize_session_state() -> None:
    """Initialize Streamlit session state variables for document management."""
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "upload_signature" not in st.session_state:
        st.session_state.upload_signature = None
    if "extracted_docs" not in st.session_state:
        st.session_state.extracted_docs = []
    if "preprocessed_docs" not in st.session_state:
        st.session_state.preprocessed_docs = []
    if "upload_errors" not in st.session_state:
        st.session_state.upload_errors = []
    if "upload_warnings" not in st.session_state:
        st.session_state.upload_warnings = []
    if "preprocessing_error" not in st.session_state:
        st.session_state.preprocessing_error = None
    if "tfidf_index" not in st.session_state:
        st.session_state.tfidf_index = None
    if "tfidf_error" not in st.session_state:
        st.session_state.tfidf_error = None
    if "ranking_output" not in st.session_state:
        st.session_state.ranking_output = None
    if "ranking_error" not in st.session_state:
        st.session_state.ranking_error = None
    if "ranking_notice" not in st.session_state:
        st.session_state.ranking_notice = None
    if "snippet_results" not in st.session_state:
        st.session_state.snippet_results = []
    if "refined_results" not in st.session_state:
        st.session_state.refined_results = []
    if "search_history" not in st.session_state:
        st.session_state.search_history = []
    if "eval_ranking" not in st.session_state:
        st.session_state.eval_ranking = None
    if "eval_error" not in st.session_state:
        st.session_state.eval_error = None
    if "evaluation_history" not in st.session_state:
        st.session_state.evaluation_history = []
    if "latest_eval_result" not in st.session_state:
        st.session_state.latest_eval_result = None


def reset_session() -> None:
    """Clear uploaded files and reset all document, search, and evaluation session state."""
    st.session_state.uploader_key += 1
    st.session_state.upload_signature = None
    st.session_state.extracted_docs = []
    st.session_state.preprocessed_docs = []
    st.session_state.upload_errors = []
    st.session_state.upload_warnings = []
    st.session_state.preprocessing_error = None
    st.session_state.tfidf_index = None
    st.session_state.tfidf_error = None
    st.session_state.ranking_output = None
    st.session_state.ranking_error = None
    st.session_state.ranking_notice = None
    st.session_state.snippet_results = []
    st.session_state.refined_results = []
    st.session_state.search_history = []
    st.session_state.eval_ranking = None
    st.session_state.eval_error = None
    st.session_state.evaluation_history = []
    st.session_state.latest_eval_result = None


def _run_preprocessing(extracted_docs: list[dict]) -> None:
    """Run Stage 3 preprocessing on extracted documents with graceful error handling."""
    if not extracted_docs:
        st.session_state.preprocessed_docs = []
        st.session_state.preprocessing_error = None
        return

    try:
        st.session_state.preprocessed_docs = preprocess_documents(extracted_docs)
        st.session_state.preprocessing_error = None
    except Exception as exc:
        st.session_state.preprocessed_docs = []
        st.session_state.preprocessing_error = (
            f"Unexpected error during text preprocessing: {exc}"
        )


def _run_tfidf_indexing(preprocessed_docs: list[dict]) -> None:
    """Build the Stage 4 TF-IDF index from preprocessed documents."""
    if not preprocessed_docs:
        st.session_state.tfidf_index = None
        st.session_state.tfidf_error = None
        return

    try:
        st.session_state.tfidf_index = build_tfidf_index(preprocessed_docs)
        st.session_state.tfidf_error = None
    except TFIDFEngineError as exc:
        st.session_state.tfidf_index = None
        st.session_state.tfidf_error = str(exc)
    except Exception as exc:
        st.session_state.tfidf_index = None
        st.session_state.tfidf_error = f"Unexpected error during TF-IDF vectorization: {exc}"


def render_sidebar() -> None:
    """Render the sidebar with project metadata and IR pipeline status."""
    with st.sidebar:
        st.header("🔍 IntelliSearch Lite")
        st.caption("ABL-2 Information Retrieval Micro-Project")
        st.divider()

        st.subheader("Pipeline Architecture")
        st.markdown(
            """
            1. **PDF Extraction** (`PyMuPDF`) — ✅ Active
            2. **Text Preprocessing** (`NLTK`) — ✅ Active
            3. **TF-IDF Vectorization** (`Scikit-learn`) — ✅ Active
            4. **Cosine Similarity Ranking** (`NumPy` / `Scikit-learn`) — ✅ Active
            5. **Snippet Extraction** (`Page References`) — ✅ Active
            6. **Refinement & Evaluation** (`Precision@K`, `Recall@K`, `MRR`) — ✅ Active
            """
        )

        st.divider()
        st.subheader("Quick Start")
        st.markdown(
            """
            1. Upload one or more `.pdf` files in **Section 1**.
            2. Inspect tokens & TF-IDF weights in **Sections 2–3**.
            3. Enter a query and refine results in **Section 4**.
            4. Review page-referenced snippets in **Section 5**.
            5. Mark manual judgments to evaluate in **Section 6**.
            """
        )

        st.divider()
        st.info("Status: **All IR Pipeline Stages Active**")


def render_upload_section() -> None:
    """Render the multi-PDF upload widget, reset control, and extraction feedback."""
    st.header("1. Upload Academic PDF Documents")
    st.caption(
        "Upload one or more text-based `.pdf` documents. Duplicate filenames are "
        "automatically disambiguated, and invalid or password-protected PDFs are skipped safely."
    )

    upload_col, action_col = st.columns([4, 1], vertical_alignment="bottom")

    with upload_col:
        uploaded_files = st.file_uploader(
            "Select one or more PDF files to extract text",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Supports multiple .pdf documents. Password-protected or empty PDFs are skipped with an error message.",
        )

    with action_col:
        if st.button(
            "Clear / Reset",
            type="secondary",
            width="stretch",
            disabled=not (
                uploaded_files
                or st.session_state.extracted_docs
                or st.session_state.upload_errors
            ),
        ):
            reset_session()
            st.rerun()

    # Re-run extraction and preprocessing only when the uploaded file batch changes.
    current_signature = (
        tuple((f.name, f.size) for f in uploaded_files) if uploaded_files else None
    )

    if current_signature != st.session_state.upload_signature:
        st.session_state.upload_signature = current_signature
        if uploaded_files:
            with st.spinner("Validating, extracting, preprocessing, and indexing PDFs..."):
                result = extract_multiple_pdfs(uploaded_files)
                st.session_state.extracted_docs = result["documents"]
                st.session_state.upload_errors = result["errors"]
                st.session_state.upload_warnings = result["warnings"]
                _run_preprocessing(result["documents"])
                _run_tfidf_indexing(st.session_state.preprocessed_docs)
                st.session_state.ranking_output = None
                st.session_state.ranking_error = None
                st.session_state.ranking_notice = None
                st.session_state.snippet_results = []
                st.session_state.refined_results = []
                st.session_state.eval_ranking = None
                st.session_state.eval_error = None
                st.session_state.evaluation_history = []
                st.session_state.latest_eval_result = None
        else:
            st.session_state.extracted_docs = []
            st.session_state.preprocessed_docs = []
            st.session_state.upload_errors = []
            st.session_state.upload_warnings = []
            st.session_state.preprocessing_error = None
            st.session_state.tfidf_index = None
            st.session_state.tfidf_error = None
            st.session_state.ranking_output = None
            st.session_state.ranking_error = None
            st.session_state.ranking_notice = None
            st.session_state.snippet_results = []
            st.session_state.refined_results = []
            st.session_state.eval_ranking = None
            st.session_state.eval_error = None
            st.session_state.evaluation_history = []
            st.session_state.latest_eval_result = None

    # Show any validation warnings (e.g., duplicate filename resolution).
    for warning_msg in st.session_state.upload_warnings:
        st.warning(warning_msg)

    # Show per-file errors without crashing the dashboard.
    for err in st.session_state.upload_errors:
        st.error(f"**{err['filename']}**: {err['error']}")

    # Display uploaded filenames list when files are present.
    if uploaded_files:
        file_labels = ", ".join(
            f"`{f.name}` ({f.size / 1024:.1f} KB)" for f in uploaded_files
        )
        st.markdown(f"**Uploaded Files ({len(uploaded_files)}):** {file_labels}")


def render_extracted_documents() -> None:
    """Display summary metrics and expandable page-by-page extracted PDF text."""
    docs = st.session_state.extracted_docs
    errors = st.session_state.upload_errors

    total_docs = len(docs)
    total_pages = sum(doc["total_pages"] for doc in docs)
    failed_count = len(errors)

    st.subheader("Extracted Document Overview")

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    with metric_col1:
        st.metric(label="Total Documents Uploaded", value=total_docs)
    with metric_col2:
        st.metric(label="Total Pages Processed", value=total_pages)
    with metric_col3:
        st.metric(label="Failed / Rejected PDFs", value=failed_count)

    if not docs:
        st.info(
            "Upload one or more valid PDF files above to view extracted text page by page."
        )
        return

    for doc_index, doc in enumerate(docs):
        empty_pages = doc.get("empty_pages", [])
        expander_label = (
            f"📄 {doc['filename']} — {doc['total_pages']} page(s)"
        )

        with st.expander(expander_label, expanded=False):
            if empty_pages:
                empty_list = ", ".join(str(p) for p in empty_pages)
                st.caption(
                    f"Note: Page(s) {empty_list} contain no extractable text."
                )

            pages = doc["pages"]
            if len(pages) > PAGES_PER_BATCH:
                batch_options = [
                    f"Pages {start + 1}–{min(start + PAGES_PER_BATCH, len(pages))}"
                    for start in range(0, len(pages), PAGES_PER_BATCH)
                ]
                selected_batch = st.selectbox(
                    "Select page range to inspect",
                    options=batch_options,
                    key=f"extract_batch_{st.session_state.uploader_key}_{doc_index}",
                )
                batch_idx = batch_options.index(selected_batch)
                visible_pages = pages[
                    batch_idx * PAGES_PER_BATCH : (batch_idx + 1) * PAGES_PER_BATCH
                ]
            else:
                visible_pages = pages

            for page in visible_pages:
                page_num = page["page_number"]
                page_text = page["text"]

                with st.container(border=True):
                    st.markdown(
                        f"**Page {page_num} of {doc['total_pages']}** "
                        f"(`{doc['filename']}`)"
                    )
                    if page_text:
                        preview_text = (
                            page_text[:MAX_PREVIEW_CHARS] + "\n... [truncated for preview]"
                            if len(page_text) > MAX_PREVIEW_CHARS
                            else page_text
                        )
                        st.text_area(
                            label=f"Extracted text for {doc['filename']} page {page_num}",
                            value=preview_text,
                            height=160,
                            disabled=True,
                            label_visibility="collapsed",
                            key=f"page_text_{st.session_state.uploader_key}_{doc_index}_{page_num}",
                        )
                    else:
                        st.caption("No extractable text found on this page.")


def render_text_preprocessing() -> None:
    """Render Stage 3 text preprocessing results with per-document and per-page expanders."""
    st.divider()
    st.header("2. Text Preprocessing")

    # Ensure preprocessing runs if extracted_docs exist (e.g., populated in tests).
    if (
        st.session_state.extracted_docs
        and not st.session_state.preprocessed_docs
        and not st.session_state.preprocessing_error
    ):
        _run_preprocessing(st.session_state.extracted_docs)

    if st.session_state.preprocessing_error:
        st.error(st.session_state.preprocessing_error)
        return

    preprocessed_docs = st.session_state.preprocessed_docs

    total_original_words = sum(
        doc["original_word_count"] for doc in preprocessed_docs
    )
    total_processed_tokens = sum(
        doc["processed_token_count"] for doc in preprocessed_docs
    )
    overall_reduction = calculate_word_reduction(
        total_original_words, total_processed_tokens
    )

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    with metric_col1:
        st.metric(label="Original Words", value=total_original_words)
    with metric_col2:
        st.metric(label="Tokens After Preprocessing", value=total_processed_tokens)
    with metric_col3:
        st.metric(label="Word Reduction", value=f"{overall_reduction:.2f}%")

    if not preprocessed_docs:
        st.info(
            "Upload one or more valid PDF files above to inspect preprocessed tokens."
        )
        return

    if any(doc.get("used_fallback_stopwords") for doc in preprocessed_docs):
        st.warning(
            "NLTK English stopwords corpus was unavailable; using built-in fallback stopwords."
        )

    st.subheader("Preprocessed Tokens by Document & Page")

    for doc_index, doc in enumerate(preprocessed_docs):
        doc_label = (
            f"🧹 {doc['filename']} — "
            f"{doc['original_word_count']} words → "
            f"{doc['processed_token_count']} tokens "
            f"({doc['word_reduction_percentage']:.2f}% reduction)"
        )

        # Keep expanders collapsed when multiple or large documents are loaded.
        expand_doc = len(preprocessed_docs) == 1 and doc["total_pages"] <= 3
        with st.expander(doc_label, expanded=expand_doc):
            doc_m1, doc_m2, doc_m3 = st.columns(3)
            with doc_m1:
                st.metric("Original Words", doc["original_word_count"])
            with doc_m2:
                st.metric("Processed Tokens", doc["processed_token_count"])
            with doc_m3:
                st.metric(
                    "Word Reduction",
                    f"{doc['word_reduction_percentage']:.2f}%",
                )

            if doc.get("errors"):
                for err in doc["errors"]:
                    st.error(f"Page {err['page_number']}: {err['error']}")

            pages = doc["pages"]
            if len(pages) > PAGES_PER_BATCH:
                batch_options = [
                    f"Pages {start + 1}–{min(start + PAGES_PER_BATCH, len(pages))}"
                    for start in range(0, len(pages), PAGES_PER_BATCH)
                ]
                selected_batch = st.selectbox(
                    "Select page range",
                    options=batch_options,
                    key=f"prep_batch_{st.session_state.uploader_key}_{doc_index}",
                )
                batch_idx = batch_options.index(selected_batch)
                visible_pages = pages[
                    batch_idx * PAGES_PER_BATCH : (batch_idx + 1) * PAGES_PER_BATCH
                ]
            else:
                visible_pages = pages

            for page in visible_pages:
                page_num = page["page_number"]
                page_label = (
                    f"Page {page_num} — "
                    f"{page['original_word_count']} words → "
                    f"{page['processed_token_count']} tokens "
                    f"({page['word_reduction_percentage']:.2f}% reduction)"
                )

                with st.expander(page_label, expanded=False):
                    p_col1, p_col2, p_col3 = st.columns(3)
                    with p_col1:
                        st.metric("Original Words", page["original_word_count"])
                    with p_col2:
                        st.metric(
                            "Tokens After Preprocessing",
                            page["processed_token_count"],
                        )
                    with p_col3:
                        st.metric(
                            "Word Reduction",
                            f"{page['word_reduction_percentage']:.2f}%",
                        )

                    if page.get("error"):
                        st.error(page["error"])
                        continue

                    if not page.get("has_text"):
                        st.caption("No extractable text found on this page.")
                        continue

                    orig_text = page["text"]
                    tokens = page["tokens"]
                    is_large_page = (
                        len(orig_text) > MAX_PREVIEW_CHARS
                        or len(tokens) > MAX_PREVIEW_TOKENS
                    )

                    show_full = False
                    if is_large_page:
                        show_full = st.checkbox(
                            "Show full original text and all tokens",
                            value=False,
                            key=f"show_full_{st.session_state.uploader_key}_{doc_index}_{page_num}",
                        )

                    display_text = (
                        orig_text
                        if show_full or len(orig_text) <= MAX_PREVIEW_CHARS
                        else orig_text[:MAX_PREVIEW_CHARS] + "\n... [truncated for preview]"
                    )
                    display_tokens = (
                        tokens
                        if show_full or len(tokens) <= MAX_PREVIEW_TOKENS
                        else tokens[:MAX_PREVIEW_TOKENS]
                    )

                    text_col, token_col = st.columns(2)
                    with text_col:
                        st.markdown("**Original Extracted Text**")
                        st.text_area(
                            label=f"Original text ({doc['filename']} page {page_num})",
                            value=display_text,
                            height=160,
                            disabled=True,
                            label_visibility="collapsed",
                            key=f"prep_orig_{st.session_state.uploader_key}_{doc_index}_{page_num}",
                        )

                    with token_col:
                        st.markdown("**Processed Tokens**")
                        tokens_str = ", ".join(display_tokens) if display_tokens else "(none)"
                        if not show_full and len(tokens) > MAX_PREVIEW_TOKENS:
                            tokens_str += f"\n... [showing first {MAX_PREVIEW_TOKENS} of {len(tokens)} tokens]"
                        st.text_area(
                            label=f"Processed tokens ({doc['filename']} page {page_num})",
                            value=tokens_str,
                            height=160,
                            disabled=True,
                            label_visibility="collapsed",
                            key=f"prep_tokens_{st.session_state.uploader_key}_{doc_index}_{page_num}",
                        )


def render_tfidf_vectorization() -> None:
    """Render Stage 4 TF-IDF index metrics, top terms, visualization, and bounded matrix preview."""
    st.divider()
    st.header("3. TF-IDF Vectorization")

    # Ensure TF-IDF index builds if preprocessed_docs exist (e.g., populated in tests).
    if (
        st.session_state.preprocessed_docs
        and st.session_state.tfidf_index is None
        and not st.session_state.tfidf_error
    ):
        _run_tfidf_indexing(st.session_state.preprocessed_docs)

    if st.session_state.tfidf_error:
        st.warning(st.session_state.tfidf_error)
        return

    tfidf_index = st.session_state.tfidf_index
    if not tfidf_index:
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Total Indexed Documents", 0)
        with m2:
            st.metric("Vocabulary Size", 0)
        with m3:
            st.metric("Document-Term Matrix", "0 × 0")
        st.info(
            "Upload and preprocess one or more valid PDF files above to build the TF-IDF matrix."
        )
        return

    rows, cols = tfidf_index["matrix_shape"]
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Total Indexed Documents", tfidf_index["num_documents"])
    with m2:
        st.metric("Vocabulary Size", tfidf_index["vocabulary_size"])
    with m3:
        st.metric("Document-Term Matrix", f"{rows} × {cols}")

    if tfidf_index.get("empty_documents"):
        empty_list = ", ".join(tfidf_index["empty_documents"])
        st.warning(
            f"The following document(s) contained no valid tokens after preprocessing "
            f"and were indexed as zero vectors: {empty_list}"
        )

    # Top weighted terms & small visualization
    st.subheader("Highest-Weighted TF-IDF Terms")
    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    doc_options = ["All Documents (Corpus Mean)"] + [
        doc["display_name"] for doc in tfidf_index["documents"]
    ]
    with ctrl_col1:
        selected_scope = st.selectbox(
            "Inspect top terms for",
            options=doc_options,
            key=f"tfidf_scope_{st.session_state.uploader_key}",
        )
    with ctrl_col2:
        max_top_n = min(25, max(5, tfidf_index["vocabulary_size"]))
        top_n = st.slider(
            "Number of top terms",
            min_value=1,
            max_value=max_top_n,
            value=min(10, max_top_n),
            key=f"tfidf_top_n_{st.session_state.uploader_key}",
        )

    selected_doc_id = None
    if selected_scope != "All Documents (Corpus Mean)":
        selected_doc_id = doc_options.index(selected_scope) - 1

    top_terms = get_term_tfidf_scores(
        tfidf_index, top_n=top_n, doc_id=selected_doc_id
    )

    if top_terms:
        top_df = pd.DataFrame(top_terms)
        score_col = "tfidf_score" if selected_doc_id is not None else "mean_tfidf"

        table_col, chart_col = st.columns(2)
        with table_col:
            st.dataframe(top_df, width="stretch", hide_index=True)
        with chart_col:
            chart_df = top_df.set_index("term")[[score_col]].rename(
                columns={score_col: "TF-IDF Weight"}
            )
            st.bar_chart(chart_df)
    else:
        st.caption("No non-zero TF-IDF terms found for the selected document.")

    # Bounded Document-Term Matrix Preview for selected terms
    st.subheader("Document-Term Matrix Preview")
    vocabulary = get_vocabulary(tfidf_index)
    default_terms = [item["term"] for item in top_terms[: min(8, len(top_terms))]]
    if not default_terms:
        default_terms = vocabulary[: min(8, len(vocabulary))]

    selected_terms = st.multiselect(
        "Select terms to inspect TF-IDF weights across documents",
        options=vocabulary,
        default=default_terms,
        max_selections=MAX_MATRIX_TERMS,
        key=f"tfidf_terms_select_{st.session_state.uploader_key}",
    )

    if selected_terms:
        matrix_df = get_document_term_matrix(
            tfidf_index,
            terms=selected_terms,
            max_docs=MAX_MATRIX_DOCS,
        )
        if rows > MAX_MATRIX_DOCS or cols > MAX_MATRIX_TERMS:
            st.caption(
                f"Showing up to {MAX_MATRIX_DOCS} documents and up to "
                f"{MAX_MATRIX_TERMS} selected terms out of the {rows} × {cols} matrix."
            )
        st.dataframe(matrix_df, width="stretch")
    else:
        st.info("Select one or more vocabulary terms above to view their TF-IDF scores.")

    # Query Vectorization Preview (Stage 4: query vector only, no similarity ranking)
    with st.expander("Query Vectorization Preview", expanded=False):
        query_input = st.text_input(
            "Enter a sample query to inspect its TF-IDF vector representation",
            placeholder="e.g., information retrieval tf-idf",
            key=f"tfidf_query_preview_{st.session_state.uploader_key}",
        )
        if query_input.strip():
            q_result = transform_query(tfidf_index, query_input)
            st.caption(
                f"Preprocessed Query Tokens: `{q_result['preprocessed_tokens']}` | "
                f"Matched Terms: `{q_result['non_zero_count']}` | "
                f"Vector L2 Norm: `{q_result['vector_norm']}`"
            )
            if q_result["matched_terms"]:
                st.dataframe(
                    pd.DataFrame(q_result["matched_terms"]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("None of the query tokens matched the indexed vocabulary.")


def _record_search_history(query: str) -> None:
    """Append a search query and timestamp to the session search history."""
    clean_query = query.strip()
    if not clean_query:
        return
    entry = {
        "query": clean_query,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    st.session_state.search_history.insert(0, entry)
    st.session_state.search_history = st.session_state.search_history[:MAX_SEARCH_HISTORY]


def _execute_search(tfidf_index: dict[str, Any], query_text: str) -> None:
    """Execute document ranking for `query_text` and update search state."""
    if not query_text.strip():
        st.session_state.ranking_output = None
        st.session_state.ranking_error = None
        st.session_state.ranking_notice = (
            "Please enter a search query with one or more keywords."
        )
        return

    try:
        st.session_state.ranking_output = rank_documents(tfidf_index, query_text)
        st.session_state.ranking_error = None
        st.session_state.ranking_notice = None
        _record_search_history(query_text)
    except RankingError as exc:
        st.session_state.ranking_output = None
        st.session_state.ranking_error = str(exc)
        st.session_state.ranking_notice = None
    except Exception as exc:
        st.session_state.ranking_output = None
        st.session_state.ranking_error = (
            f"Unexpected error while ranking documents: {exc}"
        )
        st.session_state.ranking_notice = None


def render_cosine_ranking() -> None:
    """Render Stage 5/7 search input, history, refinement filters, and ranking results."""
    st.divider()
    st.header("4. Cosine Similarity & Document Ranking")
    st.caption(
        "Enter keywords or a natural-language query to rank indexed PDFs by TF-IDF "
        "cosine similarity, then refine results using Top-K and similarity threshold controls."
    )

    tfidf_index = st.session_state.tfidf_index
    if not tfidf_index:
        st.info(
            "Upload, preprocess, and index PDF documents above before searching and ranking."
        )
        return

    query_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
    with query_col:
        search_query = st.text_input(
            "Enter search query",
            placeholder="e.g., information retrieval cosine similarity",
            key=f"ranking_query_input_{st.session_state.uploader_key}",
        )
    with btn_col:
        search_clicked = st.button(
            "Search",
            type="primary",
            width="stretch",
            key=f"ranking_search_btn_{st.session_state.uploader_key}",
        )

    if search_clicked:
        _execute_search(tfidf_index, search_query)

    # Search History controls
    if st.session_state.search_history:
        with st.expander(
            f"Search History ({len(st.session_state.search_history)})",
            expanded=False,
        ):
            history_options = [
                f"{idx + 1}. {item['query']} ({item['timestamp']})"
                for idx, item in enumerate(st.session_state.search_history)
            ]
            h_col1, h_col2, h_col3 = st.columns([4, 1, 1], vertical_alignment="bottom")
            with h_col1:
                selected_history_label = st.selectbox(
                    "Select a previous query",
                    options=history_options,
                    key=f"history_select_{st.session_state.uploader_key}",
                )
            with h_col2:
                rerun_clicked = st.button(
                    "Rerun Query",
                    width="stretch",
                    key=f"history_rerun_btn_{st.session_state.uploader_key}",
                )
            with h_col3:
                clear_history_clicked = st.button(
                    "Clear History",
                    width="stretch",
                    key=f"history_clear_btn_{st.session_state.uploader_key}",
                )

            if clear_history_clicked:
                st.session_state.search_history = []
                st.rerun()

            if rerun_clicked and selected_history_label:
                selected_idx = history_options.index(selected_history_label)
                selected_query = st.session_state.search_history[selected_idx]["query"]
                _execute_search(tfidf_index, selected_query)
                st.rerun()

    if st.session_state.ranking_notice:
        st.warning(st.session_state.ranking_notice)

    if st.session_state.ranking_error:
        st.error(st.session_state.ranking_error)
        return

    ranking_output = st.session_state.ranking_output
    if not ranking_output:
        st.session_state.refined_results = []
        st.caption("Enter a query above and click **Search** to rank indexed PDF documents.")
        return

    # Query vectorization diagnostics
    matched_labels = (
        ", ".join(
            f"`{item['term']}` ({item['tfidf_score']:.4f})"
            for item in ranking_output["matched_terms"]
        )
        if ranking_output["matched_terms"]
        else "None"
    )
    unmatched_labels = (
        ", ".join(f"`{term}`" for term in ranking_output["unmatched_terms"])
        if ranking_output["unmatched_terms"]
        else "None"
    )

    q_col1, q_col2, q_col3 = st.columns(3)
    with q_col1:
        st.metric("Query Vector Non-Zero Terms", ranking_output["non_zero_count"])
    with q_col2:
        st.metric(
            "Relevant Documents Found",
            f"{ranking_output['relevant_count']} / {ranking_output['total_documents']}",
        )
    with q_col3:
        st.metric("Query Vector L2 Norm", f"{ranking_output['vector_norm']:.4f}")

    st.markdown(f"**Matched Query Terms:** {matched_labels}")
    st.markdown(f"**Unmatched Query Terms:** {unmatched_labels}")

    if not ranking_output["has_relevant_results"]:
        if not ranking_output["preprocessed_tokens"]:
            st.warning(
                "No relevant documents found: the query contained only stop words or "
                "non-searchable characters."
            )
        else:
            st.warning(
                "No relevant documents found: none of the query terms matched the "
                "indexed document vocabulary (all cosine similarity scores are 0.0)."
            )

    # Search Results Refinement: Top-K & Minimum Similarity Threshold
    total_docs = ranking_output["total_documents"]
    top_k_options = list(range(1, total_docs + 1))
    default_top_k_idx = min(5, total_docs) - 1

    ref_col1, ref_col2 = st.columns(2)
    with ref_col1:
        top_k = st.selectbox(
            "Top-K results to display",
            options=top_k_options,
            index=default_top_k_idx,
            key=f"ranking_top_k_{st.session_state.uploader_key}",
        )
    with ref_col2:
        min_similarity = st.slider(
            "Minimum cosine similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key=f"ranking_min_sim_{st.session_state.uploader_key}",
        )

    filtered_results, threshold_filtered_count = filter_ranked_results(
        ranking_output["results"],
        top_k=top_k,
        min_similarity=min_similarity,
    )
    st.session_state.refined_results = filtered_results

    st.caption(
        f"Displaying {len(filtered_results)} of {total_docs} document(s) "
        f"(Top-K = {top_k}; {threshold_filtered_count} document(s) filtered below "
        f"similarity threshold {min_similarity:.2f})."
    )

    if not filtered_results:
        st.info(
            f"No documents meet the minimum similarity threshold ({min_similarity:.2f}). "
            f"{threshold_filtered_count} document(s) were filtered out."
        )
        return

    results_df = results_to_dataframe(filtered_results)
    st.subheader("Ranked Document Results")

    table_col, chart_col = st.columns(2)
    with table_col:
        st.dataframe(results_df, width="stretch", hide_index=True)
    with chart_col:
        if any(doc["similarity_score"] > 0.0 for doc in filtered_results):
            chart_df = results_df.set_index("Document")[["Similarity Score"]]
            st.bar_chart(chart_df)
        else:
            st.info("Relevance bar chart will appear when one or more documents match.")


def render_snippet_extraction() -> None:
    """Render Stage 6/7 query-relevant snippets with page references and safe highlighting."""
    st.divider()
    st.header("5. Snippet Extraction with Page References")

    ranking_output = st.session_state.ranking_output
    extracted_docs = st.session_state.extracted_docs
    refined_results = st.session_state.refined_results

    if not st.session_state.tfidf_index or not ranking_output:
        st.session_state.snippet_results = []
        st.info(
            "Run a search query in Section 4 above to extract query-relevant snippets "
            "with page references."
        )
        return

    if not ranking_output["has_relevant_results"]:
        st.session_state.snippet_results = []
        st.info(
            "No relevant documents matched the search query, so no snippets were extracted."
        )
        return

    if not refined_results:
        st.session_state.snippet_results = []
        st.info(
            "No documents passed the active Top-K and similarity threshold filters."
        )
        return

    ctrl_col1, ctrl_col2 = st.columns(2)
    with ctrl_col1:
        max_snippets_per_doc = st.slider(
            "Maximum snippets per document",
            min_value=1,
            max_value=5,
            value=3,
            key=f"snippet_max_count_{st.session_state.uploader_key}",
        )
    with ctrl_col2:
        max_snippet_length = st.slider(
            "Maximum snippet length (characters)",
            min_value=100,
            max_value=400,
            value=240,
            step=20,
            key=f"snippet_max_len_{st.session_state.uploader_key}",
        )

    try:
        enriched_results = attach_snippets_to_ranking(
            ranked_results=refined_results,
            extracted_documents=extracted_docs,
            query=ranking_output["query"],
            max_snippets_per_doc=max_snippets_per_doc,
            max_snippet_length=max_snippet_length,
        )
        st.session_state.snippet_results = enriched_results
    except SnippetExtractionError as exc:
        st.session_state.snippet_results = []
        st.error(f"Snippet extraction error: {exc}")
        return
    except Exception as exc:
        st.session_state.snippet_results = []
        st.error(f"Unexpected error during snippet extraction: {exc}")
        return

    for doc in enriched_results:
        sim_score = doc["similarity_score"]
        snippets = doc.get("snippets", [])
        expander_label = (
            f"Rank #{doc['rank']} — {doc['display_name']} "
            f"(Similarity: {sim_score:.4f} | {len(snippets)} snippet(s))"
        )
        expand_doc = doc["rank"] <= 3 and sim_score > 0.0

        with st.expander(expander_label, expanded=expand_doc):
            meta_col1, meta_col2, meta_col3 = st.columns(3)
            with meta_col1:
                st.markdown(f"**Rank:** #{doc['rank']}")
            with meta_col2:
                st.markdown(f"**Filename:** `{doc['filename']}` (`{doc['doc_uid']}`)")
            with meta_col3:
                st.markdown(f"**Cosine Similarity:** `{sim_score:.4f}`")

            if sim_score <= 0.0 or not snippets:
                st.caption("No query-relevant snippets found in this document.")
                continue

            for snippet in snippets:
                with st.container(border=True):
                    st.markdown(
                        f"**📄 Page {snippet['page_number']}** · "
                        f"Snippet Relevance: `{snippet['relevance_score']:.4f}`"
                    )
                    highlighted_md = highlight_snippet_markdown(
                        snippet["snippet_text"],
                        snippet["matched_terms"],
                    )
                    st.markdown(highlighted_md)
                    matched_str = ", ".join(
                        f"`{term}`" for term in snippet["matched_terms"]
                    )
                    st.caption(f"Matched Query Terms: {matched_str}")


def render_evaluation_section() -> None:
    """Render Stage 7 manual relevance judgment and IR evaluation metrics UI."""
    st.divider()
    st.header("6. IR Evaluation & Relevance Judgments")

    tfidf_index = st.session_state.tfidf_index
    if not tfidf_index:
        st.info(
            "Upload, preprocess, and index PDF documents above to evaluate retrieval quality."
        )
        return

    eval_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
    with eval_col:
        eval_query = st.text_input(
            "Enter evaluation query",
            placeholder="e.g., cosine similarity ranking",
            key=f"eval_query_input_{st.session_state.uploader_key}",
        )
    with btn_col:
        retrieve_eval_clicked = st.button(
            "Retrieve for Evaluation",
            width="stretch",
            key=f"eval_retrieve_btn_{st.session_state.uploader_key}",
        )

    if retrieve_eval_clicked:
        if not eval_query.strip():
            st.session_state.eval_ranking = None
            st.session_state.eval_error = "Please enter an evaluation query."
        else:
            try:
                st.session_state.eval_ranking = rank_documents(tfidf_index, eval_query)
                st.session_state.eval_error = None
                st.session_state.latest_eval_result = None
            except RankingError as exc:
                st.session_state.eval_ranking = None
                st.session_state.eval_error = str(exc)
            except Exception as exc:
                st.session_state.eval_ranking = None
                st.session_state.eval_error = f"Unexpected retrieval error: {exc}"

    if st.session_state.eval_error:
        st.warning(st.session_state.eval_error)

    eval_ranking = st.session_state.eval_ranking
    if eval_ranking:
        st.subheader("Manual Relevance Judgments")
        st.caption(
            "Manually mark which retrieved documents are genuinely relevant to the "
            "evaluation query. Relevance labels are never assigned automatically."
        )

        retrieved_docs = eval_ranking["results"]
        total_docs = len(retrieved_docs)
        eval_k_options = list(range(1, total_docs + 1))
        eval_k = st.selectbox(
            "Evaluation K",
            options=eval_k_options,
            index=min(5, total_docs) - 1,
            key=f"eval_k_select_{st.session_state.uploader_key}",
        )

        manually_relevant_uids: list[str] = []
        for doc in retrieved_docs:
            label = (
                f"Relevant — Rank #{doc['rank']}: {doc['display_name']} "
                f"({doc['doc_uid']}) | Similarity: {doc['similarity_score']:.4f}"
            )
            # Always default to False so relevance judgments are strictly manual.
            is_rel = st.checkbox(
                label,
                value=False,
                key=f"eval_rel_{st.session_state.uploader_key}_{eval_ranking['query']}_{doc['doc_uid']}",
            )
            if is_rel:
                manually_relevant_uids.append(doc["doc_uid"])

        if st.button(
            "Save Judgment & Evaluate",
            type="primary",
            key=f"eval_save_btn_{st.session_state.uploader_key}",
        ):
            try:
                retrieved_uids = [doc["doc_uid"] for doc in retrieved_docs]
                metrics = evaluate_search_results(
                    retrieved=retrieved_uids,
                    relevant=manually_relevant_uids,
                    k=eval_k,
                )
                record = {
                    "query": eval_ranking["query"],
                    "k": metrics["k"],
                    "retrieved": retrieved_uids,
                    "relevant": list(manually_relevant_uids),
                    "relevant_count": len(manually_relevant_uids),
                    "precision_at_k": round(metrics["precision_at_k"], 4),
                    "recall_at_k": round(metrics["recall_at_k"], 4),
                    "reciprocal_rank": round(metrics["reciprocal_rank"], 4),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                st.session_state.latest_eval_result = record
                st.session_state.evaluation_history.append(record)
            except EvaluationError as exc:
                st.error(f"Evaluation error: {exc}")

    if st.session_state.latest_eval_result:
        latest = st.session_state.latest_eval_result
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric(
                f"Precision@{latest['k']}",
                f"{latest['precision_at_k']:.4f}",
                help="Relevant documents in Top-K divided by K.",
            )
        with m2:
            st.metric(
                f"Recall@{latest['k']}",
                f"{latest['recall_at_k']:.4f}",
                help="Relevant documents in Top-K divided by total marked relevant documents.",
            )
        with m3:
            st.metric(
                "Reciprocal Rank",
                f"{latest['reciprocal_rank']:.4f}",
                help="1 / rank of the first relevant document.",
            )

    if st.session_state.evaluation_history:
        st.subheader("Evaluation Results History")
        mrr_score = mean_reciprocal_rank(st.session_state.evaluation_history)
        eval_m1, eval_m2 = st.columns(2)
        with eval_m1:
            st.metric("Evaluated Queries", len(st.session_state.evaluation_history))
        with eval_m2:
            st.metric(
                "Mean Reciprocal Rank (MRR)",
                f"{mrr_score:.4f}",
                help="Average Reciprocal Rank across all evaluated queries in this session.",
            )

        history_df = pd.DataFrame(
            [
                {
                    "Query": item["query"],
                    "K": item["k"],
                    "Relevant Marked": item["relevant_count"],
                    "Precision@K": item["precision_at_k"],
                    "Recall@K": item["recall_at_k"],
                    "Reciprocal Rank": item["reciprocal_rank"],
                    "Timestamp": item["timestamp"],
                }
                for item in st.session_state.evaluation_history
            ]
        )
        st.dataframe(history_df, width="stretch", hide_index=True)

        if st.button(
            "Clear Evaluation History",
            key=f"eval_clear_btn_{st.session_state.uploader_key}",
        ):
            st.session_state.evaluation_history = []
            st.session_state.latest_eval_result = None
            st.rerun()


def render_dashboard() -> None:
    """Render the main IntelliSearch Lite dashboard."""
    st.title("🔍 IntelliSearch Lite")
    st.subheader("PDF-Based Information Retrieval Using TF-IDF and Snippet Extraction")

    st.success(
        "Welcome to **IntelliSearch Lite**! Upload multiple PDF documents below to "
        "extract page-wise text, inspect normalized tokens and TF-IDF weights, "
        "search and rank documents by Cosine Similarity, inspect highlighted snippets "
        "with page references, and evaluate retrieval quality."
    )

    st.markdown(
        """
        **Project Objective:**  
        IntelliSearch Lite is an Information Retrieval system that ingests multiple PDF
        documents, preprocesses text, ranks documents with **TF-IDF** and **Cosine
        Similarity**, and presents relevant **text snippets with page references**.
        """
    )

    st.divider()
    render_upload_section()
    render_extracted_documents()
    render_text_preprocessing()
    render_tfidf_vectorization()
    render_cosine_ranking()
    render_snippet_extraction()
    render_evaluation_section()


def main() -> None:
    """Main application runner."""
    configure_page()
    initialize_session_state()
    render_sidebar()
    render_dashboard()


if __name__ == "__main__":
    main()
