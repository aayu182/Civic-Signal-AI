# Duplicate Detection Upgrade — Review

## Evidence Summary

Commits reviewed: `d47d029` (feature) and `537652e` (verification run).

Verification commit records all 6 checks as PASS with detailed output:
- CHECK1: DuplicateDetector model load — PASS
- CHECK2: Embedding round-trip (save/get) — PASS, keys: `['TEST-001']`
- CHECK3: `ml/train_model.py` exit 0, accuracy 66.67% — PASS
- CHECK4: `test_multilingual_detection.py` 9/9 tests passed — PASS (scores recorded)
- CHECK5: `submit_complaint` import — PASS
- CHECK6: `all_complaints` import — PASS

---

## Requirement Checks

### Req 1 — database.py uses `_safe_add_column`, no DROP/recreate
`init_db()` calls `_safe_add_column(conn, 'complaints', 'embedding', 'BLOB')` and `_safe_add_column(conn, 'complaints', 'duplicate_status', "TEXT DEFAULT 'not_duplicate'")`. `_safe_add_column` reads `PRAGMA table_info` and skips the ALTER if the column already exists. No DROP or table recreate anywhere. **PASS**

### Req 2 — Six new database functions
All six present in `database.py`:
- `save_embedding` (line ~248) — serialises float32 array to BLOB via `tobytes()`
- `get_embedding` (line ~258) — deserialises via `np.frombuffer`
- `get_all_embeddings` (line ~268) — returns `{complaint_id: np.ndarray}` dict
- `update_duplicate_status` (line ~278)
- `get_pending_review_complaints` (line ~286)
- `get_complaints_with_embedding` (line ~294)

**PASS**

### Req 3 — Model `paraphrase-multilingual-MiniLM-L12-v2`
`_MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'` in `ml/duplicate_detection.py`. **PASS**

### Req 4 — DuplicateDetector required methods
All seven present: `encode`, `cosine_similarity`, `load_embeddings_from_db`, `add_to_cache`, `get_or_encode`, `find_duplicates`, `evaluate_thresholds`. **PASS**

### Req 5 — `find_duplicates` return dict keys
Each returned dict contains all eight required keys: `complaint_id`, `group_id`, `raw_similarity`, `location_match`, `department_match`, `penalised_similarity`, `duplicate_status`, `reason`. Verified in `find_duplicates` results.append block. **PASS**

### Req 6 — `explain_duplicate` function
Module-level function `explain_duplicate(result_dict: dict) -> str` present and returns a formatted string covering similarity label, location penalty note, same-location, same-department and decision text. **PASS**

### Req 7 — submit_complaint.py integration
- Session state guard: `if 'embeddings_loaded' not in st.session_state:` — loads embeddings once per session. **PASS**
- Saves embedding after submission: `save_embedding(complaint_id, embedding)`. **PASS**
- Calls `update_duplicate_status(complaint_id, dup_status)`. **PASS**
- Passes `new_department=department` to `find_duplicates`. **PASS**
- Shows explainability output: `st.caption(explain_duplicate(best_match))`. **PASS**

### Req 8 — all_complaints.py Pending Duplicate Review
Section present with `get_pending_review_complaints()`, confirm button sets status to `auto_duplicate` and calls `st.rerun()`, reject button sets `not_duplicate` and calls `st.rerun()`. **PASS**

### Req 9 — test_multilingual_detection.py covers 9 test cases + evaluate_thresholds
Test cases 1–7 as labelled entries, cases 8–9 as inline assertions. `detector.evaluate_thresholds(labelled)` called at the end. Verification commit confirms 9/9 PASS. **PASS**

### Req 10 — requirements.txt entries
`sentence-transformers>=2.3.0` and `numpy>=1.24.0` both present. **PASS**

### Req 11 — Protected files untouched
`git diff 79ff8b3 HEAD -- ml/preprocessing.py ml/urgency_prediction.py ml/department_classifier.py pages/issue_groups.py pages/analytics.py assets/style.css data/sample_complaints.csv` produces empty output — zero changes. **PASS**

### Req 12 — All 6 verification commands passed
Verification commit `537652e` records CHECK1–CHECK6 each PASS with output detail. **PASS**

---

## Findings

No blockers identified.
