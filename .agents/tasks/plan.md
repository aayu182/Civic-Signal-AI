# Implementation Plan — CivicSignal AI

## Dependency Graph (read this first)

```
data/sample_complaints.csv
        ↓
ml/preprocessing.py          (no internal deps)
        ↓
ml/department_classifier.py  (imports preprocessing)
ml/duplicate_detection.py    (imports preprocessing)
ml/urgency_prediction.py     (no internal deps)
ml/train_model.py            (imports classifier, preprocessing, reads CSV)
        ↓
database.py                  (stdlib only — no ML deps)
        ↓
pages/submit_complaint.py    (imports database, all ml modules)
pages/all_complaints.py      (imports database)
pages/issue_groups.py        (imports database)
pages/analytics.py           (imports database)
        ↓
app.py                       (imports database, all pages, calls train_model)
assets/style.css             (loaded by app.py)
```

**Import safety rules (avoid circular imports):**
- `ml/` modules never import from `database.py` or `pages/`.
- `database.py` never imports from `ml/` or `pages/`.
- `pages/` modules import from `database.py` and `ml/`; never from each other.
- `app.py` is the only file that imports everything.
- Every `ml/` module and both `pages/` packages need an `__init__.py` (empty is fine).

---

## Implementation Plan

- [ ] 1. Create the directory skeleton and empty `__init__.py` files.
      Make all required directories and placeholder `__init__.py` files so Python
      package imports resolve correctly from the first step onward.
      Files to create:
        - `ml/__init__.py`  (empty)
        - `pages/__init__.py`  (empty)
        - `models/`  (directory, no files yet)
        - `data/`    (directory)
        - `assets/`  (directory)
      Verify: `python -c "import os; dirs=['ml','pages','models','data','assets']; [print(d, os.path.isdir(d)) for d in dirs]"` from project root — all print `True`.

- [ ] 2. Create `requirements.txt`.
      List exact minimum versions for all dependencies.
      File: `requirements.txt`
      Contents:
      ```
      streamlit>=1.28.0
      scikit-learn>=1.3.0
      nltk>=3.8.1
      pandas>=2.0.0
      numpy>=1.24.0
      plotly>=5.17.0
      joblib>=1.3.0
      ```
      Verify: `pip install -r requirements.txt` completes without errors.

- [ ] 3. Create `data/sample_complaints.csv`.
      Hand-craft a CSV with columns: `title, description, location, department, urgency`.
      Requirements:
      - At least 60 rows total.
      - At least 10 rows per department (6 departments × 10 = 60 minimum).
      - Departments: Road Maintenance, Water Supply, Electricity Department,
        Sanitation Department, Drainage Department, Public Safety Department.
      - Varied locations (at least 6 distinct areas).
      - Urgency values: High / Medium / Low.
      - Descriptions realistic, varied length, include emergency/safety keywords
        in High rows so the urgency scorer fires correctly.
      - No real PII — fictional names and places only.
      File: `data/sample_complaints.csv`
      Verify: `python -c "import pandas as pd; df=pd.read_csv('data/sample_complaints.csv'); print(df.shape, df.columns.tolist(), df['department'].value_counts().to_dict())"` — shape ≥ (60, 5), all 6 departments present.

- [ ] 4. Create `ml/preprocessing.py`.
      Single public function `clean_text(text: str) -> str`.
      Steps inside the function:
        1. Lowercase.
        2. Strip punctuation and digits via `re.sub`.
        3. Tokenize with `nltk.word_tokenize`.
        4. Remove English stopwords from `nltk.corpus.stopwords`.
        5. Join tokens and return.
      At module load, silently download `punkt`, `punkt_tab`, and `stopwords` with
      `nltk.download(..., quiet=True)` so imports never fail on a fresh machine.
      File: `ml/preprocessing.py`
      Verify: `python -c "from ml.preprocessing import clean_text; print(clean_text('The road near Main Street has potholes!'))"` — prints a clean lowercase string with no stopwords.

- [ ] 5. Create `ml/urgency_prediction.py`.
      Single public function `predict_urgency(text: str, group_report_count: int) -> str`.
      Rule-based scoring (explicitly NOT ML):
      - Emergency keyword list: `['emergency', 'danger', 'fire', 'flood', 'collapse',
        'accident', 'injury', 'dead', 'death', 'leak', 'burst', 'explosion']` → +3 each hit.
      - Safety keyword list: `['unsafe', 'risk', 'hazard', 'broken', 'damaged',
        'blocked', 'overflow', 'sparking', 'electrocution']` → +2 each hit.
      - `group_report_count >= 10` → +2.
      - `group_report_count >= 5` → +1 (not stacked with the ≥10 bonus).
      - Score ≥ 4 → "High"; score ≥ 2 → "Medium"; else → "Low".
      Function must work on cleaned or raw text (lowercase internally first).
      File: `ml/urgency_prediction.py`
      Verify: `python -c "from ml.urgency_prediction import predict_urgency; print(predict_urgency('dangerous flood emergency', 12), predict_urgency('minor crack', 1))"` — prints `High Low`.

- [ ] 6. Create `ml/department_classifier.py`.
      Class `DepartmentClassifier` with these methods:
      - `__init__()`: define `self.departments` list and `self.model_path /
        self.vectorizer_path` pointing to `models/department_model.pkl` and
        `models/dept_tfidf.pkl`. Load saved models if they exist.
      - `train(texts: list[str], labels: list[str])`: fit `TfidfVectorizer` +
        `MultinomialNB`, save both `.pkl` files with `joblib.dump`.
      - `predict(text: str) -> str`: vectorize and predict. If model not loaded,
        fall back to `_keyword_fallback(text)`.
      - `get_confidence(text: str) -> dict[str, float]`: return `{dept: prob}` dict.
      - `_keyword_fallback(text: str) -> str`: keyword→department mapping covering
        obvious words for all 6 departments; return best match or "Public Safety
        Department" as default.
      Keyword fallback mapping (use these exact groupings):
        - Road Maintenance: road, pothole, street, pavement, bridge, highway, traffic.
        - Water Supply: water, pipe, tap, supply, tank, borewell, pump.
        - Electricity Department: electricity, power, light, wire, transformer, outage, voltage.
        - Sanitation Department: garbage, waste, trash, sanitation, clean, litter, dustbin.
        - Drainage Department: drain, sewage, sewer, flood, waterlogging, overflow, gutter.
        - Public Safety Department: crime, theft, assault, security, police, street light, accident.
      No circular imports — do NOT import from `database.py`.
      File: `ml/department_classifier.py`
      Verify: `python -c "from ml.department_classifier import DepartmentClassifier; d=DepartmentClassifier(); print(d.predict('water pipe leaking from road'))"` — prints a department name.

- [ ] 7. Create `ml/duplicate_detection.py`.
      Class `DuplicateDetector` with these methods:
      - `__init__()`: set `self.threshold = 0.75`, `self.location_penalty = 0.6`,
        `self.vectorizer_path = 'models/tfidf_vectorizer.pkl'`, load vectorizer if
        it exists (else `self.vectorizer = None`).
      - `find_duplicates(new_text, new_location, existing_df) -> list[tuple]`:
        If `existing_df` is empty or None, return `[]`.
        Steps:
          1. `clean_text` both new and existing descriptions (import from `ml.preprocessing`).
          2. Build corpus = existing cleaned texts + [new cleaned text].
          3. If `self.vectorizer` is None, fit a fresh `TfidfVectorizer` on corpus
             and save it; else transform corpus.
          4. Cosine similarity between new vector and all existing vectors.
          5. For each existing complaint, if same location → keep raw score; if
             different location → multiply by `self.location_penalty`.
          6. Return sorted list of `(complaint_id, adjusted_score, group_id)` for
             all entries where adjusted_score ≥ threshold.
      - `update_vectorizer(all_texts: list[str])`: refit on all_texts, save pkl.
      Edge cases: handle NaN descriptions; guard against single-document corpus
      (cosine similarity is undefined — return `[]`).
      File: `ml/duplicate_detection.py`
      Verify: `python -c "import pandas as pd; from ml.duplicate_detection import DuplicateDetector; d=DuplicateDetector(); print(d.find_duplicates('pothole on main road', 'Area A', pd.DataFrame()))"` — prints `[]`.

- [ ] 8. Create `ml/train_model.py`.
      Script that trains and saves the department classifier.
      Steps:
        1. Load `data/sample_complaints.csv` with pandas.
        2. Drop rows with null `description` or `department`.
        3. Apply `clean_text` to each description.
        4. Split 80/20 train/test with `train_test_split(random_state=42)`.
        5. Instantiate `DepartmentClassifier`, call `.train(X_train, y_train)`.
        6. Predict on `X_test`, print `accuracy_score` and `classification_report`.
        7. Print "Models saved to models/" on success.
      Provide a module-level `train_if_missing()` function (called from `app.py`)
      that only runs training when `models/department_model.pkl` is absent, to avoid
      re-training on every app launch.
      File: `ml/train_model.py`
      Verify: `python ml/train_model.py` from project root — prints accuracy ≥ 0.5 and saves files to `models/`; subsequent run prints "Models already exist, skipping training."

- [ ] 9. Create `database.py`.
      All DB logic in one file; uses only stdlib `sqlite3`, `datetime`, `uuid`.
      DB file: `civic_signal.db` in the project root.
      Functions to implement:
      - `init_db()`: CREATE TABLE IF NOT EXISTS for both tables (schema from spec).
        Called at app startup.
      - `add_complaint(complaint_id, citizen_name, title, description, location,
        department, urgency, status, group_id, similarity_score) -> None`.
      - `get_all_complaints() -> pd.DataFrame`: returns full table as DataFrame.
      - `get_complaint_by_id(complaint_id) -> dict | None`.
      - `update_complaint_status(complaint_id, new_status) -> None`.
      - `get_all_groups() -> pd.DataFrame`.
      - `get_group_by_id(group_id) -> dict | None`.
      - `update_group_count(group_id) -> None`: increments `total_reports` by 1.
      - `add_group(group_id, issue_title, location, department, urgency) -> None`:
        inserts new issue_groups row with `total_reports=1, status='Pending'`.
      - `search_complaints(query='', department='', urgency='', status='') -> pd.DataFrame`:
        SQL WHERE with LIKE for text search + exact matches for filters.
      - `get_stats() -> dict`: single query returning
        `{total, groups, duplicates, high_priority, pending, resolved}`.
        `duplicates` = complaints where `similarity_score > 0` (they were matched
        to an existing group rather than creating a new one).
      Import `pandas` at the top; return DataFrames where specified.
      File: `database.py`
      Verify: `python -c "import database; database.init_db(); print('DB OK')"` — prints `DB OK` and creates `civic_signal.db`.

- [ ] 10. Create `assets/style.css`.
       Complete CSS file covering:
       - CSS variables: `--primary: #1E3A5F`, `--accent: #2E86AB`, `--bg: #F4F6F9`,
         `--card-bg: #FFFFFF`, `--text: #2C3E50`, `--border-radius: 8px`.
       - `.metric-card`: white background, `box-shadow: 0 2px 8px rgba(0,0,0,0.1)`,
         border-radius, padding, centered text.
       - `.metric-value`: font-size 2rem, font-weight 700, color `--primary`.
       - `.metric-label`: font-size 0.85rem, color #6B7280.
       - Urgency badges: `.badge-high` (red bg), `.badge-medium` (orange bg),
         `.badge-low` (green bg) — pill shape.
       - Status badges: `.badge-pending` (yellow), `.badge-inprogress` (blue),
         `.badge-resolved` (green).
       - `.sidebar .stRadio` dark background `#1E3A5F`, white text.
       - `.stButton > button`: primary color background, white text, border-radius,
         hover state slightly darker.
       - `.complaint-card`: border-left 4px solid `--accent`, margin-bottom 1rem,
         padding 1rem, background white, shadow.
       - Responsive: on mobile (max-width 768px) `.metric-card` takes full width.
       File: `assets/style.css`
       Verify: file is valid CSS with no parse errors — `python -c "open('assets/style.css').read(); print('CSS OK')"` prints `CSS OK`.

- [ ] 11. Create `pages/submit_complaint.py`.
       Function `show_submit_complaint()` — called by `app.py`.
       Full complaint submission flow:
         1. `st.header("📝 Submit a Complaint")`.
         2. Form fields: `citizen_name` (text), `title` (text), `description`
            (text_area, min 20 chars validated), `location` (selectbox with ≥8
            area options), `category_hint` (optional selectbox matching department list).
         3. On submit:
            a. Validate non-empty + description length ≥ 20.
            b. Generate `complaint_id = "CMP-" + uuid4().hex[:8].upper()`.
            c. `clean_text(description)` via preprocessing.
            d. `DepartmentClassifier().predict(cleaned)` → `department`. Show
               confidence if model is loaded (use `get_confidence`).
            e. `DuplicateDetector().find_duplicates(description, location,
               get_all_complaints())` → `matches`.
            f. If matches: use the `group_id` of the highest-score match, set
               `similarity_score` = that score, call `update_group_count(group_id)`.
               Set `status = "Pending"`.
            g. If no matches: generate `group_id = "GRP-" + uuid4().hex[:8].upper()`,
               `similarity_score = 0.0`, call `add_group(...)`, `status = "Pending"`.
            h. `predict_urgency(description, group_report_count)` → `urgency`.
               `group_report_count` = current group's `total_reports` (fetch from DB
               after updating, or default to 1).
            i. `add_complaint(...)`.
            j. `update_vectorizer(all texts from refreshed complaints df)`.
            k. Show success box with complaint_id, department, urgency, group info.
               If duplicate: show st.info with "X citizens reported the same issue."
         4. All errors go into `st.error()`.
       File: `pages/submit_complaint.py`
       Verify: app loads the page without import errors — `python -c "import pages.submit_complaint"` exits cleanly.

- [ ] 12. Create `pages/all_complaints.py`.
       Function `show_all_complaints()`.
       Layout:
         - Search bar (`st.text_input`) + three `st.selectbox` filters: department,
           urgency, status (each with an "All" default option).
         - Call `search_complaints(query, dept, urgency, status)` to get filtered df.
         - Show row count.
         - For each row, `st.expander(f"{complaint_id} — {title}")` containing:
             - Two-column grid: left = complaint detail fields, right = status change.
             - Status change: `st.selectbox` + "Update Status" button that calls
               `update_complaint_status(id, new_status)` then `st.rerun()`.
         - If df is empty, `st.info("No complaints found.")`.
       File: `pages/all_complaints.py`
       Verify: `python -c "import pages.all_complaints"` exits cleanly.

- [ ] 13. Create `pages/issue_groups.py`.
       Function `show_issue_groups()`.
       Layout:
         - Two filter selectboxes: department, urgency.
         - Fetch `get_all_groups()`, apply filters, sort by `total_reports` descending.
         - Display count of groups shown.
         - For each group, render a `st.expander(f"🔗 {issue_title} — {total_reports} reports")`:
             - Group metadata: location, department, urgency badge, status badge,
               created_at.
             - Fetch member complaints with
               `get_all_complaints()[df.group_id == group_id]`.
             - Show member list: complaint_id, citizen_name, created_at, similarity_score.
         - If empty, `st.info("No issue groups found.")`.
       File: `pages/issue_groups.py`
       Verify: `python -c "import pages.issue_groups"` exits cleanly.

- [ ] 14. Create `pages/analytics.py`.
       Function `show_analytics()`.
       Sections:
         1. Date-range filter: `st.date_input` for start/end; filter complaints df.
         2. Row 1 — two charts side by side (`st.columns(2)`):
            - Grouped bar: complaints by department × urgency (Plotly).
            - Pie: complaints by status.
         3. Row 2 — two charts:
            - Line: daily complaint count over last 30 days.
            - Bar/heatmap: complaints by location × department (use a stacked bar if
              heatmap is complex).
         4. Row 3 — full width:
            - Horizontal bar: top-10 issue groups by `total_reports`.
         5. Summary table: top duplicate groups with group_id, issue_title, total_reports,
            department, urgency.
       All charts use Plotly Express or Plotly Graph Objects; no Matplotlib.
       Handle empty dataframe gracefully (show `st.info` instead of crashing).
       File: `pages/analytics.py`
       Verify: `python -c "import pages.analytics"` exits cleanly.

- [ ] 15. Create `app.py`.
       Main entry point; ties everything together.
       Structure:
         1. `st.set_page_config(page_title="CivicSignal AI", layout="wide",
            page_icon="🏙️")` — must be the FIRST Streamlit call.
         2. Load CSS: `st.markdown(f"<style>{open('assets/style.css').read()}</style>",
            unsafe_allow_html=True)`.
         3. `from database import init_db; init_db()`.
         4. `from ml.train_model import train_if_missing; train_if_missing()`.
         5. Sidebar: `st.sidebar.title("🏙️ CivicSignal AI")`, then
            `st.sidebar.radio("Navigation", [...])` storing choice in
            `st.session_state["page"]`. Pages: Home Dashboard, Submit Complaint,
            All Complaints, Duplicate Groups, Analytics, About.
         6. Route by session_state page:
            - "Home Dashboard" → render inline (metric cards + 5 Plotly charts, all
              from `get_stats()` and live queries).
            - "Submit Complaint" → `from pages.submit_complaint import show_submit_complaint; show_submit_complaint()`.
            - "All Complaints" → `from pages.all_complaints import show_all_complaints; show_all_complaints()`.
            - "Duplicate Groups" → `from pages.issue_groups import show_issue_groups; show_issue_groups()`.
            - "Analytics" → `from pages.analytics import show_analytics; show_analytics()`.
            - "About" → inline about section (project description, tech stack table,
              team, limitations).
         7. Home Dashboard metric cards: Total Complaints, Unique Issue Groups,
            Duplicate Complaints, High Priority, Pending, Resolved — all from
            `get_stats()`.
         8. Home Dashboard charts (Plotly):
            - Bar: complaints per department.
            - Pie: by urgency.
            - Grouped bar: pending vs resolved per department.
            - Line: daily trend last 30 days.
            - Horizontal bar: top 5 issue groups.
         9. All imports inside route branches (lazy) to avoid heavy import at startup.
            Exception: `database` and `train_model` are imported at top level.
       File: `app.py`
       Verify: `python -c "import ast, sys; ast.parse(open('app.py').read()); print('Syntax OK')"` — prints `Syntax OK`. Full run: `streamlit run app.py` opens in browser with no errors.

- [ ] 16. Create `README.md`.
       Sections:
         1. Project title + badge-style description.
         2. Features summary (bullet list).
         3. Tech stack table.
         4. Folder structure (code block).
         5. Installation steps:
            ```
            git clone / download zip
            cd "CivicSignal AI"
            pip install -r requirements.txt
            streamlit run app.py
            ```
         6. How it works — ML pipeline explanation (preprocessing → TF-IDF →
            cosine similarity → Naive Bayes classification → rule-based urgency).
         7. Test cases: 3 pairs of similar complaints that should trigger duplicate
            detection (titles + descriptions).
         8. Viva/FAQ section: 5 questions with answers covering duplicate detection
            approach, urgency scoring rationale, why Naive Bayes, limitations, and
            how the system scales.
         9. Limitations section.
         10. License (MIT).
       File: `README.md`
       Verify: file renders correctly in any Markdown viewer; `python -c "open('README.md').read(); print('README OK')"`.

---

## Build & Run Commands

```
# Install dependencies
pip install -r requirements.txt

# Train models (also happens automatically on first app launch)
python ml/train_model.py

# Run the app
streamlit run app.py
```

## Potential Pitfalls & Notes for the Coder

1. **NLTK data on first run**: `preprocessing.py` must call all three downloads
   (`punkt`, `punkt_tab`, `stopwords`) before any tokenization. The `punkt_tab`
   resource is required by newer NLTK versions; omitting it causes a `LookupError`.

2. **TF-IDF with a single document**: `cosine_similarity` on a single-row matrix
   against itself is 1.0, but when `existing_df` is empty the function must return
   `[]` before vectorizing. Guard this with `if existing_df is None or len(existing_df) == 0`.

3. **`st.set_page_config` must be first**: Any Streamlit call before it raises a
   `StreamlitAPIException`. Do not call any page import at module level in `app.py`
   that itself calls Streamlit functions — keep all page imports inside the route
   branches.

4. **Models directory**: `joblib.dump` will raise `FileNotFoundError` if `models/`
   does not exist. Create it with `os.makedirs('models', exist_ok=True)` at the top
   of `train()` and `update_vectorizer()`.

5. **Circular import prevention**: `ml/` modules must never import `database`.
   The `submit_complaint` page receives the existing complaints DataFrame already
   fetched and passes it to `DuplicateDetector.find_duplicates`. The detector never
   touches the DB itself.

6. **`st.rerun()` not `st.experimental_rerun()`**: Streamlit ≥ 1.28 uses `st.rerun()`.
   Using the old name raises an `AttributeError`.

7. **Windows path separators**: use `os.path.join` or forward-slash strings rather
   than backslash literals in Python file paths to keep code portable.

8. **Session state initialisation**: initialise `st.session_state["page"]` before
   the sidebar radio so it has a default on first load:
   `if "page" not in st.session_state: st.session_state["page"] = "Home Dashboard"`.

9. **sample_complaints.csv quality**: The Naive Bayes model needs enough per-class
   examples. With 60 rows and an 80/20 split, the test set has ~12 rows. Accuracy
   may be modest; that is fine — print the classification report so the evaluator
   can see per-class performance.

10. **pandas `to_datetime` on SQLite timestamps**: SQLite stores timestamps as text.
    Call `pd.to_datetime(df['created_at'])` explicitly in analytics before date
    filtering to avoid `TypeError`.
