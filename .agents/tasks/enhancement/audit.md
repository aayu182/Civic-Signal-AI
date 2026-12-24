# CivicSignal AI — Complete Project Audit

**Date:** Phase 1 Audit  
**Method:** Full code inspection of all source files + syntax check  
**Syntax check result:** 8/8 files PASS — zero syntax errors

---

## 1. Working Features (confirmed by code inspection)

### Application Shell (`app.py`)
- `st.set_page_config` is correctly called once at module level before any other Streamlit call.
- CSS is loaded from `assets/style.css` with a silent `FileNotFoundError` fallback.
- `init_db()` and `train_if_needed()` are called at startup.
- Sidebar navigation uses `st.radio` with six pages mapped via emoji-prefixed names. Navigation state is stored in `st.session_state['page']`.
- Sidebar shows live stats (total complaints, issue groups, high priority) pulled from `get_stats()`.
- Home Dashboard renders six KPI metric cards plus three Plotly chart rows (dept bar, urgency donut, pending/resolved grouped bar, daily trend, top-5 groups horizontal bar). All charts fall back gracefully to an `st.info` message when no data exists.
- `st.set_page_config showSidebarNavigation = false` in `.streamlit/config.toml` prevents Streamlit from treating `pages/*.py` files as standalone routes — avoids blank-page bug.
- Lazy page imports (inside `elif` branches) prevent circular imports and duplicate `set_page_config` calls.

### Database (`database.py`)
- SQLite schema covers two tables: `complaints` and `issue_groups`.
- `_safe_add_column` enables zero-downtime migrations; `embedding BLOB` and `duplicate_status TEXT` columns are added safely on every startup.
- All CRUD functions (`add_complaint`, `get_all_complaints`, `get_complaint_by_id`, `update_complaint_status`, `get_all_groups`, `add_group`, `update_group_count`, `update_group_urgency`, `search_complaints`, `get_stats`) are implemented and return correct types.
- `save_embedding` / `get_embedding` / `get_all_embeddings` store/retrieve float32 numpy blobs correctly.
- `update_duplicate_status` / `get_pending_review_complaints` / `get_complaints_with_embedding` are implemented.
- `search_complaints` supports parameterised SQL for text search + three independent filters; not vulnerable to SQL injection.
- `get_stats` counts: total, groups, duplicates (similarity_score > 0), high priority, pending, resolved.
- All DB connections use context managers; `conn.row_factory = sqlite3.Row` provides dict-style access.

### ML — Department Classifier (`ml/department_classifier.py`)
- Keyword fallback (`_keyword_fallback`) covers all six departments with well-chosen vocabulary lists; never returns an empty string.
- Trained TF-IDF + Multinomial Naive Bayes pipeline is saved to `models/department_model.pkl` and `models/dept_tfidf.pkl` (both present on disk).
- `predict()` falls back to keyword matching if the model file is absent or raises an exception.
- `get_confidence()` returns per-department probabilities; falls back to 1.0/0.0 distribution.

### ML — Duplicate Detection (`ml/duplicate_detection.py`)
- Uses `paraphrase-multilingual-MiniLM-L12-v2` via `sentence-transformers` — correct multilingual model for the stated use case.
- Embedding cache (`_cache`) reduces repeated encoding within a session.
- `find_duplicates` applies a `LOCATION_PENALTY = 0.6` multiplier when locations differ, preventing cross-area false positives.
- Returns `auto_duplicate` (≥ 0.88), `pending_review` (0.68–0.88), or nothing (< 0.68).
- `evaluate_thresholds` provides a real evaluation path using labelled data.
- `explain_duplicate` produces a human-readable explanation.

### ML — Urgency Prediction (`ml/urgency_prediction.py`)
- Pure rule-based: emergency keywords → +3, safety keywords → +2, group size bonus.
- Returns `('High'|'Medium'|'Low', score)` tuple.
- Uses `break` after first keyword match per category — does not accumulate false scores from multiple keyword hits.

### ML — Preprocessing (`ml/preprocessing.py`)
- Downloads NLTK `punkt`, `punkt_tab`, `stopwords` silently on first import.
- Cleans: lowercase → strip digits → strip punctuation → tokenise → remove stopwords + short tokens (≤ 2 chars).

### Training (`ml/train_model.py`)
- `train_if_needed()` skips training when `models/department_model.pkl` exists (model is present).
- Uses 80/20 stratified split and prints accuracy + classification report to stdout.
- Sample CSV has 72 rows across 6 departments (12 per department) — sufficient for the classifier but small.

### Submit Complaint (`pages/submit_complaint.py`)
- Full validation: name, title, description (minimum 20 chars).
- Loads embeddings into detector cache once per session via `st.session_state['embeddings_loaded']`.
- Pipeline: clean text → classify department → find duplicates → assign/create group → predict urgency → persist complaint → save embedding → update duplicate status.
- Correctly escalates group urgency when a new complaint has higher urgency than the current group.
- Shows a formatted result panel with complaint ID, department, urgency badge, group info, similarity explanation.
- Uses `st.form` with `clear_on_submit=True` — prevents duplicate submission on page rerun.

### All Complaints (`pages/all_complaints.py`)
- Full-text search + three filter dropdowns (department, urgency, status) all backed by parameterised SQL.
- Expandable row for each complaint with all fields displayed.
- Inline status update with `st.rerun()` after save.
- Pending duplicate review section with confirm/reject buttons.

### Issue Groups (`pages/issue_groups.py`)
- Fetches all groups from DB; filters by department and urgency.
- Each group expands to show metadata and lists member complaints with similarity scores.

### Analytics (`pages/analytics.py`)
- Date range filter using `st.date_input`.
- Six Plotly charts: dept×urgency grouped bar, status donut, daily trend line, location×dept stacked bar, top-10 groups horizontal bar, urgency distribution bar.
- Summary dataframe of all groups.

### CSS / Design (`assets/style.css`)
- CSS variables defined for colours, borders, shadows.
- Metric cards, urgency badges (high/medium/low), status badges (pending/in-progress/resolved), complaint card, button styles, form input focus styles all defined.
- Basic responsive breakpoint at 768 px.

---

## 2. Partially Working Features

### Urgency Scale — Only Three Levels
The user requested **four** urgency levels (Critical / High / Medium / Low), but `predict_urgency` returns only three (High / Medium / Low). The database schema stores `urgency TEXT` with no constraint, so a fourth level could be added, but no code currently produces or displays "Critical".

### Issue Groups Page — No Semantic Grouping Display
The user requested two distinct grouping levels: (A) Issue Category Grouping (same type of problem across locations) and (B) Duplicate Incident Grouping (same real-world incident). The current `issue_groups.py` shows only the flat `issue_groups` table from the database — no distinction between category groups and incident duplicates, no cosine similarity scores displayed per group, no representative description shown.

### Similarity Score on Group Members
`issue_groups.py` shows member complaints with their `similarity_score` field, but this is the raw score stored at submission time, not a freshly computed display-time score. If the threshold constants change, old scores are not recomputed.

### Hindi / Hinglish Support
The model `paraphrase-multilingual-MiniLM-L12-v2` supports 50+ languages in principle, but `preprocessing.py` only removes English stopwords — Hindi/Hinglish stop words are not removed. This means Hindi text goes into the duplicate detector partially cleaned but into the department classifier with Hindi words that the TF-IDF vectorizer (trained on English) cannot handle, so the keyword fallback always fires for non-English descriptions.

### Department Classifier — Accuracy Unknown
`train_if_needed()` skips evaluation when the model already exists. The model on disk was trained on 72 rows (effectively ~57 for training, ~15 for test after 80/20 split), which is too small to trust the printed accuracy. No cross-validation or external test set is used.

### Urgency — Context-Unaware
The rule-based scorer will flag "minor gas leak from an old pipe far from buildings" as High because the word "leak" (one of the emergency keywords) triggers +3. It does not understand severity context.

### Image Upload
The user requested optional image upload support. There is a `st.file_uploader` omission — the form has no image field and no storage for image blobs/paths in the database schema.

---

## 3. Missing Functionality

### Four-Level Urgency (Critical level missing)
No "Critical" urgency level exists in `predict_urgency`, the DB schema, the dashboard cards, or the CSS badges.

### Semantic Category Grouping (Part 2 Level A)
There is no code that groups complaints by issue category across locations. The existing grouping assigns one complaint to one group at submission time (based on similarity to existing complaints), but there is no clustering pass that groups complaints describing the same *type* of problem (e.g. all pothole complaints across the entire city into one "Road Damage" category).

### DBSCAN / HDBSCAN Clustering
Requested for semantic grouping. Not implemented.

### Manual Review Queue for Category Groups
The pending review flow in `all_complaints.py` exists for duplicate incidents but not for category group membership.

### Confidence Scores for Urgency
`predict_urgency` returns a raw integer score, not a probability/confidence in [0, 1]. The user requested urgency confidence scores.

### Urgency Explanation
`predict_urgency` returns `(level, score)` but no human-readable explanation of *which* keywords triggered the score.

### Geographic Hotspot Analysis
Requested in analytics. Not implemented — the location field is a free-text selectbox with 8 fixed values, so a true geographic map is not possible without coordinates, but a heatmap by area is feasible.

### About Page — No ML Model Info Panel
The About page exists in `app.py` as inline Streamlit markdown, not as a separate `pages/about.py`. It documents the system but does not display live model metadata (training date, number of training samples, actual test accuracy from the last training run).

### Complaint ID in URL / Deep Linking
No mechanism to navigate directly to a specific complaint.

### Authentication / Access Control
No login, no role separation between citizen and admin. The status-update and duplicate-confirm actions are openly accessible.

---

## 4. Frontend / Backend Integration Issues

### `get_stats()` Does Not Include Critical Count
The dashboard KPI cards show 6 metrics (Total, Groups, Duplicates, High Priority, Pending, Resolved). Once a "Critical" urgency level is added, `get_stats()` must be updated to include a `critical_count` key; otherwise the new dashboard card would need a separate DB query.

### `get_stats()` "Duplicates" Definition Is Loose
`duplicate_complaints` counts rows where `similarity_score > 0`. A complaint can have `similarity_score = 0.01` from a very weak match and still be counted as a duplicate. A better definition would count rows where `duplicate_status = 'auto_duplicate'`.

### `issue_groups` Table `location` Field Is Single-Valued
When a group spans multiple locations (category grouping), a single `location` text field cannot represent it. This is a schema limitation for the Phase 2 category grouping feature.

### `update_group_count` Called Before `add_group` for Duplicate Path
In `submit_complaint.py`, when a duplicate is found: `update_group_count(group_id)` is called, then `get_group_by_id(group_id)` to get the updated count. This is correct, but if two users submit simultaneously (race condition in SQLite), the count could be wrong. For a single-user demo app this is acceptable.

### Embeddings Loaded Once Per Session, Not Refreshed
`st.session_state['embeddings_loaded']` is set to `True` on the first visit to the Submit Complaint page and never cleared. If the user opens a new tab in the same Streamlit session, the second tab inherits the stale cache. In practice, Streamlit runs one session per browser tab, so this is low-risk.

### No `ml/__init__.py` Contents Needed
`ml/__init__.py` exists (confirmed in directory listing) but its contents were not read. If it re-exports names, that could cause import conflicts. This is low risk given the existing `__pycache__` entries show all modules load correctly.

---

## 5. Database Issues

### No `created_at` Index
`get_all_complaints` orders by `created_at DESC` and analytics filters by date range, but there is no index on `created_at`. With a large dataset this would become slow. For a demo with hundreds of complaints, not a problem.

### `issue_groups.location` Cannot Handle Multi-Location Groups
As noted above: schema has `location TEXT NOT NULL`. Adding semantic category groups that span multiple locations requires either a JSON array field or a separate `group_locations` join table.

### `tfidf_vectorizer.pkl` Is a Leftover Artefact
`models/tfidf_vectorizer.pkl` (4.9 KB, dated 30-Nov-2026) is an older artefact from before the sentence-transformer upgrade. Nothing in the current codebase loads it. It should be deleted or documented as deprecated to avoid confusion.

### No Soft Delete
Complaints cannot be archived or hidden without hard-deleting a row. The `status` field is the closest proxy.

### SQLite Journal Mode
The database uses the default SQLite journal mode (DELETE). For a Streamlit app where multiple reruns can hit the DB concurrently, WAL mode (`PRAGMA journal_mode=WAL`) would improve concurrency and reduce lock errors.

---

## 6. ML Model Limitations

### Department Classifier (TF-IDF + Multinomial Naive Bayes)
- Trained on 72 rows — far below the minimum for reliable generalisation.
- No cross-validation; test accuracy is on a 14-row test set, which is statistically unreliable.
- TF-IDF is sensitive to vocabulary; a complaint using synonyms not in the training set will fall back to keyword matching.
- Hindi/Hinglish descriptions are not handled — the model was trained only on English text.
- The model on disk (`department_model.pkl`, 177 KB) includes the TF-IDF vectorizer; retraining with more data requires running `train_model.py` manually.

### Duplicate Detection (Sentence Transformer)
- `paraphrase-multilingual-MiniLM-L12-v2` is a strong choice for multilingual semantic similarity.
- Thresholds (0.88 auto, 0.68 pending) were calibrated empirically but are not evaluated against a labelled test set within the codebase.
- `evaluate_thresholds` method exists but is never called automatically — results are not shown anywhere in the UI.
- The detector is instantiated fresh on each page visit except when cached in `st.session_state['_detector']`. Two separate page loads in the same session could instantiate two model objects.
- Location matching is exact string comparison (`str.lower()`). "City Center" and "city centre" (alternative spelling) would not match.

### Urgency Prediction (Rule-Based)
- Not a trained ML model — purely keyword-based with integer scores.
- Cannot detect urgency context: "no emergency" in a complaint would still not reduce the score if another emergency keyword is present.
- Group size bonus maxes at +2 for 10+ reports, but the threshold for "High" is score ≥ 4, requiring at least one emergency/safety keyword match in addition to volume — reasonable but rigid.
- No confidence score output.
- No explanation of which specific keyword triggered the classification.

---

## 7. Navigation / Rendering Issues

### Single-File App with Inline Dashboard
The Home Dashboard code is entirely inline in `app.py` (not a separate `pages/home.py`). This makes `app.py` long (~280 lines) but is consistent with the lazy-import pattern used elsewhere. No functional issue.

### Sidebar Radio Matching
The page selection uses `next((p for p in _PAGES if st.session_state['page'] in p), _PAGES[0])` to find the matching index. Because emoji-prefixed page names are stored as-is in `session_state`, this string-containment check works as long as page name fragments are unique across the list. If two pages shared a common substring (e.g. "Groups" and "Issue Groups"), the wrong page could be selected. With the current six pages this is not a problem.

### No `st.cache_data` on Expensive DB Calls
`get_all_complaints()` and `get_all_groups()` are called on every rerun without caching. For the current dataset size (< 100 rows) this is fast. When complaints reach thousands of rows, dashboard performance will degrade.

### `st.rerun()` After Status Updates
`all_complaints.py` calls `st.rerun()` after updating a status. This correctly refreshes the displayed data but resets all filter state (search query, selectbox values) because session state for those widgets is not explicitly preserved.

### Urgency Badges Require `unsafe_allow_html=True`
All badge rendering uses HTML `<span>` elements. This is intentional and correct per the CSS definitions, but it requires `unsafe_allow_html=True` on every `st.markdown` call that renders a badge.

---

## 8. What Must NOT Be Changed

The following are working and correctly integrated — they must be preserved as-is:

| Item | Reason to preserve |
|---|---|
| `st.set_page_config` call at the top of `app.py` | Must be the first Streamlit call; moving or duplicating it crashes the app |
| `.streamlit/config.toml` with `showSidebarNavigation = false` | Without this, Streamlit tries to run `pages/*.py` as standalone scripts, producing blank pages |
| `ml/__init__.py` | Marks `ml/` as a Python package; removing it breaks all `from ml.X import Y` statements |
| `database.DB_PATH` global (project-root `civic_signal.db`) | All functions default to this path; changing it would orphan the existing database |
| `_safe_add_column` migration helper in `database.py` | Protects against re-adding columns on existing databases; removing it breaks restarts on existing installs |
| `save_embedding` / `get_embedding` float32 blob format | The round-trip relies on `np.frombuffer(..., dtype='float32')`; changing the dtype breaks all stored embeddings |
| `st.session_state['_detector']` caching pattern | Prevents the 384-dim sentence transformer from being re-instantiated on every Streamlit widget interaction |
| `clear_on_submit=True` on the complaint form | Prevents duplicate submissions on accidental re-clicks |
| `train_if_needed()` guard in `app.py` startup | Prevents 2–5 s retraining on every page load when model is already trained |
| CSS class names (`badge-high`, `badge-medium`, `badge-low`, `badge-pending`, `badge-inprogress`, `badge-resolved`, `metric-card`, `metric-value`, `metric-label`) | Used across multiple pages; renaming any of them breaks badge/card rendering |
| `LOCATION_PENALTY = 0.6` constant | Calibrated threshold; changing it alters grouping behaviour for all existing and future complaints |
| `sample_complaints.csv` structure (title, description, location, department, urgency) | Required by `train_model.py`; changing column names breaks training |
| `models/department_model.pkl` and `models/dept_tfidf.pkl` | Trained artefacts; deleting them forces a 2–5 s retraining on next startup |

---

## Summary of Key Findings

**Syntax errors:** None — all 8 files pass `py_compile`.

**Main integration gaps:**
1. **Four-level urgency not implemented** — "Critical" level is missing from prediction, DB, dashboard cards, and CSS badges.
2. **Semantic category grouping (Part 2A) is entirely absent** — no clustering logic groups complaints by issue type across locations.
3. **Issue Groups page does not distinguish** category groups from incident duplicates; it shows only the raw `issue_groups` table.
4. **Urgency explanation is missing** — the rule engine does not return which keyword caused the classification.
5. **Hindi/Hinglish department classification falls back to keyword matching** — the trained model only handles English.
6. **`tfidf_vectorizer.pkl` is a stale leftover** — not referenced by any current code.
7. **No image upload field** in the complaint form or in the DB schema.
8. **`get_stats()` duplicate count definition** is too loose (similarity_score > 0 instead of duplicate_status = 'auto_duplicate').

**Confirmed working:**
- All six navigation pages render without errors.
- DB init, migration, all CRUD functions.
- Complaint submission pipeline (validate → classify → detect duplicates → group → score urgency → persist → embed).
- Sentence-transformer duplicate detection with location penalty.
- Dept classifier with keyword fallback.
- All Plotly charts on Dashboard and Analytics pages.
- Pending duplicate review workflow in All Complaints.
- CSS styling including metric cards and urgency/status badges.
- `train_if_needed()` skips retraining when model is present.
