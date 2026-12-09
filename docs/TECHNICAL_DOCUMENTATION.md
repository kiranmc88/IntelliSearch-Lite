# IntelliSearch Lite — Technical Documentation

**Project Title:** PDF-Based Information Retrieval Using TF-IDF and Snippet Extraction  
**Architecture:** Modular Python IR Pipeline + Streamlit Web Dashboard

---

## 1. System Architecture

IntelliSearch Lite follows a clean layered architecture separating core Information Retrieval algorithms (`src/`) from presentation and session state orchestration (`app.py`):

```text
+-------------------------------------------------------------------------+
|                        Streamlit UI Layer (app.py)                      |
|  - Multi-PDF Upload & Validation Feedback                               |
|  - Paginated Preprocessing & TF-IDF Inspection                          |
|  - Search Bar, History, Top-K & Similarity Threshold Controls           |
|  - Highlighted Page-Referenced Snippets & Manual IR Evaluation          |
+------------------------------------+------------------------------------+
                                     |
         +---------------------------+---------------------------+
         |                           |                           |
         v                           v                           v
+-----------------+        +-------------------+       +------------------+
| pdf_extractor.py| -----> | text_preprocessing| ----> | tfidf_engine.py  |
| (PyMuPDF)       |        | (NLTK + Regex)    |       | (TfidfVectorizer)|
+-----------------+        +-------------------+       +------------------+
         |                           |                           |
         | (Original page text)      | (Query preprocessing)     | (Matrix & query vec)
         v                           v                           v
+-----------------------------------+                  +------------------+
|       snippet_extractor.py        | <--------------- |    ranking.py    |
|  (Sentence Match + Page Refs)     |  (Ranked docs)   | (Cosine Sim.)    |
+-----------------------------------+                  +------------------+
                                                                 |
                                                                 v
                                                       +------------------+
                                                       |  evaluation.py   |
                                                       | (P@K, R@K, MRR)  |
                                                       +------------------+
```

---

## 2. End-to-End Data Flow

1. **Upload & Validation (`src/pdf_extractor.py`):**
   - `extract_multiple_pdfs(file_inputs)` processes each uploaded file independently, disambiguating duplicate filenames (`resolve_duplicate_filename`), validating `.pdf` extension, non-empty size, and `%PDF-` magic header (`validate_pdf_bytes`).
   - `extract_text_from_pdf(file_bytes, filename)` opens each valid stream with `pymupdf.open(stream=..., filetype="pdf")`, rejects encrypted (`doc.needs_pass`), 0-page, or all-empty PDFs, and returns structured page records (`page_number` 1-indexed, `text` stripped, and `empty_pages`).
2. **Preprocessing (`src/text_preprocessing.py`):**
   - `preprocess_documents(extracted_docs)` runs `preprocess_text(page_text)` on every non-empty page while preserving `filename`, `total_pages`, `empty_pages`, `page_number`, and original `text`, and computing `original_word_count`, `processed_token_count`, and `word_reduction_percentage`.
3. **TF-IDF Indexing (`src/tfidf_engine.py`):**
   - `build_tfidf_index(preprocessed_docs)` aggregates each document's Stage 3 tokens (`extract_document_tokens`), assigns `doc_id` (`0..N-1`), `doc_uid` (`"doc_1".."doc_N"`), and disambiguated `display_name`, and fits Scikit-learn's `TfidfVectorizer(lowercase=False, token_pattern=r"\S+")` to produce the sparse `(num_documents, vocabulary_size)` document-term matrix.
4. **Query Vectorization & Ranking (`src/tfidf_engine.py` + `src/ranking.py`):**
   - `rank_documents(tfidf_index, query)` transforms the raw user query using `transform_query(tfidf_index, query)` (which applies Stage 3 `preprocess_text` to raw strings and maps tokens into the fitted `TfidfVectorizer` space).
   - `compute_cosine_similarity(query_vector, tfidf_matrix)` computes cosine similarity across all indexed documents, sorts descending by `(-similarity_score, doc_id)`, and assigns 1-indexed `rank`.
5. **Search Refinement (`app.py`):**
   - `filter_ranked_results(results, top_k, min_similarity)` removes documents below `min_similarity` and slices the ordered list to `top_k`, preserving original rank order and reporting how many documents were filtered.
6. **Snippet Extraction (`src/snippet_extractor.py`):**
   - `attach_snippets_to_ranking(ranked_results, extracted_documents, query, ...)` retrieves each document's original Stage 2 page records (`extracted_documents[doc_id]["pages"]`), extracts top query-relevant sentences/windows per document (`extract_snippets_from_document`) with exact 1-indexed `page_number`, and passes them to `highlight_snippet_markdown` for safe Markdown display.
7. **Manual Relevance Evaluation (`src/evaluation.py`):**
   - Users inspect retrieved documents in Section 6, manually check genuinely relevant documents, and invoke `evaluate_search_results(retrieved, relevant, k)` and `mean_reciprocal_rank(evaluation_history)`.

---

## 3. Text Preprocessing (`src/text_preprocessing.py`)

`preprocess_text(text)` executes five sequential operations:

1. **Lowercase Conversion (`to_lowercase`):** Converts all characters to lowercase.
2. **Text Cleaning (`clean_text`):** Replaces characters outside `[a-z0-9\s]` with spaces (`re.compile(r"[^a-z0-9\s]")`) and collapses repeated whitespace (`re.compile(r"\s+")`). Replacing non-alphanumeric characters with spaces splits compound terms like `TF-IDF` into `tf` and `idf` while retaining numbers (`2026`, `v2`).
3. **Tokenization (`tokenize_text`):** Splits on `" "` and discards empty tokens.
4. **Stop-Word Removal (`remove_stopwords`):** Filters English stop words loaded via `get_english_stopwords()`. Checks `nltk.data.find("corpora/stopwords")`, attempts a silent `nltk.download("stopwords", quiet=True)` if missing, and falls back gracefully to `_FALLBACK_STOPWORDS` if NLTK resources are unavailable or offline.
5. **Stemming (`stem_tokens`):** Applies NLTK's `PorterStemmer` to reduce morphological variants (e.g., `"retrieval"`, `"retrieving"` → `"retriev"`).

Word reduction percentage is calculated by `calculate_word_reduction`:

$$\text{Word Reduction (\%)} = \max\left(0,\; \frac{\text{Original Words} - \text{Processed Tokens}}{\text{Original Words}} \times 100\right)$$

---

## 4. TF-IDF Representation (`src/tfidf_engine.py`)

Because Stage 3 already performs lowercasing, noise removal, stop-word filtering, and stemming, `build_tfidf_index` configures:

```python
TfidfVectorizer(lowercase=False, token_pattern=r"\S+")
```

This avoids redundant preprocessing and preserves single-character alphanumeric tokens. Using Scikit-learn's default `smooth_idf=True` and `norm="l2"`:

$$\text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$

$$\text{tfidf}(t, d) = \text{tf}(t, d) \times \text{idf}(t)$$

Each non-empty document vector $\mathbf{d}$ is L2-normalized ($\|\mathbf{d}\|_2 = 1$). Documents with zero valid tokens remain aligned in the matrix as all-zero rows and are tracked in `empty_documents`. If all documents have zero tokens, `TFIDFEngineError` is raised.

For UI scalability, `get_document_term_matrix` slices the sparse `tfidf_matrix` columns and rows **before** calling `.toarray()`.

---

## 5. Cosine Similarity & Document Ranking (`src/ranking.py`)

`compute_cosine_similarity` delegates to `sklearn.metrics.pairwise.cosine_similarity(query_vector, tfidf_matrix)` to compute:

$$\cos(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2 \, \|\mathbf{d}\|_2}$$

- Zero query vectors (empty, stopword-only, or out-of-vocabulary queries) and zero document vectors safely produce `0.0` without `NaN` values.
- `np.clip(scores, 0.0, 1.0)` guards against minor floating-point overshoot.
- `rank_documents` sorts entries by `(-score, doc_id)` so higher similarity ranks first and ties break deterministically, assigning 1-indexed `rank` while preserving `doc_id`, `doc_uid`, `filename`, and `display_name`.

---

## 6. Snippet Extraction & Page References (`src/snippet_extractor.py`)

- **Original Text Preservation:** `extract_snippets_from_document` reads directly from Stage 2 `document["pages"]`, iterating page by page so every snippet carries the exact 1-indexed `page_number` of the page containing that sentence. Empty or missing-text pages are skipped immediately.
- **Sentence Segmentation & Matching:** `split_into_sentences` splits on sentence-ending punctuation (`(?<=[.!?])\s+`) and newlines (`\n+`). `_score_sentence_against_query` scans alphanumeric spans (`[A-Za-z0-9]+`) and matches each word via Stage 3 `preprocess_text` against deduplicated `query_stems`.
- **Snippet Relevance Score:** Kept completely separate from Stage 5 document cosine similarity:

$$\text{Snippet Relevance} = 0.8 \times \frac{|\text{Unique Matched Stems}|}{|\text{Query Stems}|} + 0.2 \times \min\left(\frac{\text{Total Term Hits}}{3 \times |\text{Query Stems}|},\; 1.0\right)$$

- **Bounding & Deduplication:** `truncate_snippet_around_matches` centers long sentences around the first matched span and snaps to word boundaries within `max_snippet_length` characters. Candidate snippets are sorted by `(-relevance_score, page_number, sentence_idx)` and deduplicated per document by normalized lowercase text.

---

## 7. Search Refinement (`app.py`)

- **Top-K Control:** Selectbox bounded by `[1, total_indexed_documents]` (default `min(5, total_docs)`).
- **Minimum Similarity Threshold:** Slider `[0.0, 1.0]` (`step=0.05`) applied via `filter_ranked_results`, displaying exact filtered document counts.
- **Search History:** `_record_search_history` stores up to `MAX_SEARCH_HISTORY = 25` queries with timestamps in `st.session_state.search_history`, supporting query selection, rerunning, and clearing.
- **Safe Highlighting:** `highlight_snippet_markdown` escapes Markdown metacharacters (`\`, `$`, `*`, `_`, `` ` ``) in non-highlighted segments and wraps matched words in Markdown bold (`**word**`) without `unsafe_allow_html=True`.

---

## 8. IR Evaluation Metrics (`src/evaluation.py`)

All metrics operate strictly on manually marked relevance sets (`relevant`) and ordered retrieved identifiers (`retrieved`), deduplicating `retrieved` in rank order so duplicate IDs cannot inflate scores:

- **Precision@K (`precision_at_k`):**

$$\text{Precision@}K = \frac{|\text{Relevant} \cap \text{Top-}K(\text{Retrieved})|}{K}$$

- **Recall@K (`recall_at_k`):**

$$\text{Recall@}K = \frac{|\text{Relevant} \cap \text{Top-}K(\text{Retrieved})|}{|\text{Relevant}|} \quad (0.0 \text{ if } |\text{Relevant}| = 0)$$

- **Reciprocal Rank (`reciprocal_rank`):**

$$\text{RR} = \begin{cases} \dfrac{1}{\text{rank}_1}, & \text{if at least one relevant document is retrieved} \\ 0.0, & \text{otherwise} \end{cases}$$

- **Mean Reciprocal Rank (`mean_reciprocal_rank`):**

$$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \text{RR}_q$$

---

## 9. Module Responsibilities Summary

| File | Primary Responsibility |
| :--- | :--- |
| `src/pdf_extractor.py` | PDF validation, duplicate filename resolution, PyMuPDF page-wise text extraction |
| `src/text_preprocessing.py` | Lowercasing, cleaning, tokenization, NLTK stopword removal (with fallback), Porter stemming |
| `src/tfidf_engine.py` | Scikit-learn `TfidfVectorizer` index construction, vocabulary, bounded matrix preview, query vectorization |
| `src/ranking.py` | Cosine similarity computation, deterministic descending document ranking, DataFrame formatting |
| `src/snippet_extractor.py` | Page-accurate original-text snippet extraction, relevance scoring, truncation, deduplication |
| `src/evaluation.py` | `Precision@K`, `Recall@K`, `Reciprocal Rank`, `MRR`, and input validation |
| `app.py` | Streamlit UI, session state management, search refinement controls, safe highlighting, manual judgment UI |
