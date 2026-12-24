# Training Summary — Phase 5

## Models Trained / Loaded

| Model | Type | Status |
|-------|------|--------|
| `IssueCategoryGrouper` | Sentence Transformer (`paraphrase-multilingual-MiniLM-L12-v2`) — in-memory centroids, no .pkl saved | Loaded & centroids built ✅ |
| `DepartmentClassifier` | TF-IDF + Multinomial Naive Bayes | Trained & saved to `models/department_model.pkl` ✅ |
| `predict_urgency` | Rule-based scorer (keyword + location scoring) | Loaded & tested ✅ |

---

## Category Centroid Build Status

All 7 keyword-bearing categories produced a 384-dimensional centroid vector.
`Other` has no keywords so its centroid is intentionally skipped.

| Category | Centroid Shape | L2 Norm |
|----------|---------------|---------|
| Road & Pothole | (384,) | 3.5283 |
| Garbage & Waste | (384,) | 4.4600 |
| Water Supply | (384,) | 3.8777 |
| Electricity | (384,) | 4.4697 |
| Drainage | (384,) | 4.1874 |
| Public Safety | (384,) | 4.9404 |
| Sanitation | (384,) | 4.6324 |
| Other | — | (no keywords — skipped) |

**Status: OK**

---

## Urgency Prediction — 5 Sample Tests

| # | Text | Urgency | Confidence | Reason |
|---|------|---------|-----------|--------|
| 1 | Fallen electric wire on main road near school | **CRITICAL** | 1.00 | +5 (critical keyword: "electric wire"); +2 (sensitive location: "school"); +2 (sensitive location: "main road") |
| 2 | Large pothole causing accidents on highway | **CRITICAL** | 1.00 | +5 (critical keyword: "accident"); +2 (sensitive location: "highway"); +2 (medium keyword: "pothole") |
| 3 | Garbage accumulation near residential area | **MEDIUM** | 0.25 | +2 (medium keyword: "garbage") |
| 4 | Minor road crack in park | **LOW** | 0.00 | No urgency indicators found. |
| 5 | Paani pipeline burst ho gayi sadak par | **MEDIUM** | 0.38 | +3 (high keyword: "pipeline burst") |

---

## Department Classifier Training Results

- **Dataset:** 71 rows, 6 departments (`data/sample_complaints.csv`)
- **Split:** 56 train / 15 test (80/20, stratified)
- **Test Accuracy:** 66.67%

| Department | Precision | Recall | F1 |
|-----------|----------|--------|-----|
| Drainage Department | 1.00 | 0.33 | 0.50 |
| Electricity Department | 0.67 | 1.00 | 0.80 |
| Public Safety Department | 0.67 | 0.67 | 0.67 |
| Road Maintenance | 0.33 | 0.33 | 0.33 |
| Sanitation Department | 1.00 | 1.00 | 1.00 |
| Water Supply | 0.67 | 1.00 | 0.80 |

---

## Changes Made to `ml/train_model.py`

1. Added `test_semantic_grouper()` — imports `IssueCategoryGrouper`, calls `build_category_centroids()`, prints shape and norm for each category centroid.
2. Added `test_urgency_prediction()` — imports `predict_urgency`, runs it on the 5 sample texts above, prints level, confidence, and explanation.
3. The `if __name__ == '__main__':` guard already existed; it now calls `test_semantic_grouper()`, then `test_urgency_prediction()`, then `train_models()`.
4. No changes to department classifier training logic.
5. Fixed Windows cp1252 encoding error by replacing Unicode box-drawing characters (`─`) with ASCII hyphens in print strings.
