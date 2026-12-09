# IntelliSearch Lite

**PDF-Based Information Retrieval Using TF-IDF and Snippet Extraction**

---

## Project Overview

IntelliSearch Lite is an academic Information Retrieval (IR) application built with Python and Streamlit. It ingests multiple uploaded PDF documents, extracts page-wise text, normalizes and stems tokens, builds a TF-IDF document-term matrix, ranks documents via Cosine Similarity, extracts query-relevant snippets with exact 1-indexed page references, and evaluates retrieval effectiveness using manually judged IR metrics.

---

## Features

- **Multi-PDF Upload & Page-Wise Extraction:** Validates `.pdf` files, handles duplicate filenames, rejects corrupted, 0-byte, image-only, or password-protected PDFs safely, and preserves 1-indexed page numbers.
- **Text Preprocessing Pipeline:** Performs lowercase conversion, punctuation/special-character removal (preserving alphanumeric terms), whitespace normalization, tokenization, English stop-word removal (NLTK with built-in offline fallback), and `PorterStemmer` stemming, along with word-reduction metrics and paginated inspection.
- **TF-IDF Vectorization:** Uses Scikit-learn's `TfidfVectorizer` on preprocessed tokens to generate the document-term matrix, extract sorted vocabulary, inspect highest-weighted terms with a bar chart, preview selected matrix slices, and vectorize sample queries.
- **Cosine Similarity & Document Ranking:** Computes L2-normalized cosine similarity between the query vector and indexed documents, ranks documents in descending order starting at Rank 1, and displays matched/unmatched query terms and a relevance score bar chart.
- **Snippet Extraction with Page References:** Extracts query-relevant sentences from original Stage 2 page text (never stemmed tokens), ranks and deduplicates snippets per document, centers long sentences around matches within a configurable character limit, and preserves exact PDF filenames and 1-indexed page numbers.
- **Search Results Refinement:** Supports Top-K selection (`1..N`, default `5`), minimum cosine similarity threshold filtering with filtered counts, session-scoped search history with timestamped rerun/clear controls, and safe Markdown bold highlighting of matched query terms.
- **Manual IR Evaluation:** Computes `Precision@K`, `Recall@K`, `Reciprocal Rank (RR)`, and `Mean Reciprocal Rank (MRR)` strictly from user-marked manual relevance judgments (never auto-labeled by similarity score).

---

## Technology Stack

- **Python** — Core programming language
- **Streamlit** — Interactive web interface and `AppTest` testing framework
- **PyMuPDF (`pymupdf`)** — PDF validation and page-wise text extraction
- **NLTK** — Stop-word removal and `PorterStemmer` stemming
- **scikit-learn** — `TfidfVectorizer` and `cosine_similarity`
- **pandas** — Tabular matrix, ranking, and evaluation displays
- **NumPy** — Sparse/dense numerical vector operations

---

## Project Structure

```text
IntelliSearchLite/
├── app.py                              # Main Streamlit dashboard (Sections 1–6)
├── requirements.txt                    # Python package dependencies
├── README.md                           # Project overview, setup, usage, and testing guide
├── docs/
│   └── TECHNICAL_DOCUMENTATION.md      # Detailed IR architecture, formulas, and data flow
├── src/
│   ├── __init__.py                     # Package metadata
│   ├── pdf_extractor.py                # Stage 2: PDF validation and page-wise text extraction
│   ├── text_preprocessing.py           # Stage 3: Lowercasing, cleaning, tokenization, stopwords, stemming
│   ├── tfidf_engine.py                 # Stage 4: Scikit-learn TfidfVectorizer index and query vectors
│   ├── ranking.py                      # Stage 5: Cosine similarity computation and document ranking
│   ├── snippet_extractor.py            # Stage 6: Page-accurate snippet extraction and scoring
│   └── evaluation.py                   # Stage 7: Precision@K, Recall@K, RR, and MRR metrics
├── tests/
│   ├── test_pdf_extractor.py           # Stage 2 unit tests
│   ├── test_text_preprocessing.py      # Stage 3 unit and AppTest tests
│   ├── test_tfidf_engine.py            # Stage 4 unit and AppTest tests
│   ├── test_ranking.py                 # Stage 5 unit and AppTest tests
│   ├── test_snippet_extractor.py       # Stage 6 unit and AppTest tests
│   └── test_evaluation.py              # Stage 7 unit, refinement, and AppTest tests
├── sample_pdfs/                        # Optional directory for sample PDF documents
└── assets/                             # Optional static project assets
```

---

## Installation (Windows PowerShell)

1. Navigate to the project root directory:
   ```powershell
   cd "d:\5th sem\IR\abl2\IntelliSearchLite"
   ```

2. Create a Python virtual environment (if not already created):
   ```powershell
   python -m venv venv
   ```

3. Activate the virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

4. Install required dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

5. Run the Streamlit application:
   ```powershell
   streamlit run app.py
   ```
   *(Or directly without activating the environment: `.\venv\Scripts\streamlit.exe run app.py`)*

---

## Usage

1. **Upload PDFs (Section 1):** Select one or more text-based `.pdf` files. Inspect extracted text per document and page under **Extracted Document Overview**.
2. **Inspect Preprocessing (Section 2):** Expand documents and pages to compare original extracted text against preprocessed tokens, word counts, and word reduction percentages.
3. **Explore TF-IDF Index (Section 3):** Review total indexed documents, vocabulary size, matrix dimensions, highest-weighted terms, the bar chart, the bounded document-term matrix preview, and the optional **Query Vectorization Preview**.
4. **Search, Rank & Refine (Section 4):** Enter a search query and click **Search**. Use **Top-K results to display** and **Minimum cosine similarity threshold** to refine results, or open **Search History** to rerun or clear previous queries.
5. **Inspect Snippets with Page References (Section 5):** Expand ranked documents to read original-text snippets with bold-highlighted matched terms, snippet relevance scores, and exact 1-indexed page numbers.
6. **Evaluate Retrieval Quality (Section 6):** Enter an evaluation query, click **Retrieve for Evaluation**, manually check which retrieved documents are genuinely relevant, select `K`, and click **Save Judgment & Evaluate** to compute `Precision@K`, `Recall@K`, `Reciprocal Rank`, and session-wide `Mean Reciprocal Rank (MRR)`.

---

## Testing

Run the complete automated test suite (unit tests and Streamlit `AppTest` integration tests across Stages 2–7):

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Test Suite Coverage
- `tests/test_pdf_extractor.py` — Single/multi-page PDF extraction, blank page handling, duplicate filenames, corrupt/encrypted/0-byte PDF rejection.
- `tests/test_text_preprocessing.py` — Lowercasing, punctuation/alphanumeric cleaning, tokenization, stop-word removal, NLTK fallback handling, `PorterStemmer`, page-number preservation, and `AppTest` UI pagination.
- `tests/test_tfidf_engine.py` — TF-IDF index construction, vocabulary extraction, bounded matrix slicing, controlled TF-IDF math verification, query vectorization, empty documents/vocabulary, duplicate documents, and `AppTest` UI rendering.
- `tests/test_ranking.py` — Controlled cosine similarity math, descending ranking, rank assignment, empty/stopword/unmatched/mixed queries, empty documents, duplicate filenames, invalid index errors, and `AppTest` search execution.
- `tests/test_snippet_extractor.py` — Page-number accuracy from multi-page PDFs, Stage 3 stemmed matching, multi-snippet ranking, duplicate elimination, empty/missing pages, max snippet length centering, ranking separation, and `AppTest` snippet display.
- `tests/test_evaluation.py` — `Precision@K`, `Recall@K`, `Reciprocal Rank`, `MRR`, empty/invalid inputs, duplicate ID deduplication, Top-K/threshold filtering, safe Markdown highlighting, search history, and manual judgment `AppTest` flow.

---

## Limitations

- **Lexical Matching Only:** Retrieval matches exact stemmed vocabulary terms; synonyms, semantic paraphrases, and conceptual similarity are not supported.
- **Porter Stemming Behavior:** Aggressive stemming (e.g., `"information"` → `"inform"`, `"retrieval"` → `"retriev"`) improves recall across inflections but can occasionally conflate distinct words sharing a stem.
- **PDF Extraction Constraints:** Relies on `PyMuPDF` text extraction (`page.get_text("text")`), so scanned/image-only PDFs without embedded text (no OCR) are rejected or skipped per blank page. Complex multi-column layouts may split sentences across line breaks.
- **Hyphenated Terms:** Stage 3 cleaning splits hyphenated terms such as `TF-IDF` into separate tokens (`tf`, `idf`), so queries using `TF-IDF` match both tokens whereas `tfidf` is treated as a single distinct token.
- **Session-Scoped Persistence:** Uploaded documents, TF-IDF index, search history, and manual evaluation judgments live only in Streamlit `st.session_state` and are cleared on browser reload or **Clear / Reset**.
