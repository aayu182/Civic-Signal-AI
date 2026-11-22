# 🏙️ CivicSignal AI — Smart Public Complaint Intelligence System

> A college minor project demonstrating AI/ML-driven civic complaint management using
> Python, Streamlit, Scikit-learn, and SQLite.

---

## ✨ Features

- **AI Duplicate Detection** — TF-IDF + Cosine Similarity groups near-duplicate complaints
  so the administration sees how many citizens report the same issue.
- **Department Classification** — Multinomial Naive Bayes automatically routes each
  complaint to the correct municipal department.
- **Urgency Scoring** — Rule-based keyword analysis labels complaints High / Medium / Low.
- **Admin Dashboard** — Live KPI cards + 5 Plotly charts, all from real database queries.
- **Complaint Management** — Search, filter, expand, and update complaint status.
- **Issue Groups** — View all duplicate clusters with per-group citizen count.
- **Analytics Page** — Date-filtered charts covering trends, locations, departments.
- **SQLite Persistence** — All data stored locally; no external services required.

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit ≥ 1.28 |
| Backend | Python 3.9+ |
| NLP | NLTK (tokenisation, stopwords) |
| Vectorisation | TF-IDF (Scikit-learn) |
| Duplicate Detection | Cosine Similarity |
| Classification | Multinomial Naive Bayes |
| Urgency | Rule-based keyword scoring |
| Database | SQLite (stdlib `sqlite3`) |
| Data Processing | Pandas, NumPy |
| Visualisation | Plotly Express / Graph Objects |
| Model Persistence | Joblib |

---

## 📁 Folder Structure

```
CivicSignal AI/
│
├── app.py                  ← Main Streamlit entry point
├── database.py             ← All SQLite logic
├── requirements.txt
├── README.md
│
├── ml/
│   ├── __init__.py
│   ├── preprocessing.py    ← clean_text()
│   ├── duplicate_detection.py  ← DuplicateDetector
│   ├── department_classifier.py  ← DepartmentClassifier (NB + TF-IDF)
│   ├── urgency_prediction.py  ← predict_urgency() (rule-based)
│   └── train_model.py      ← Training script + train_if_needed()
│
├── models/                 ← Saved .pkl files (auto-created)
│   ├── department_model.pkl
│   ├── dept_tfidf.pkl
│   └── tfidf_vectorizer.pkl
│
├── data/
│   └── sample_complaints.csv  ← 60-row labelled training set
│
├── pages/
│   ├── __init__.py
│   ├── submit_complaint.py
│   ├── all_complaints.py
│   ├── issue_groups.py
│   └── analytics.py
│
└── assets/
    └── style.css           ← Blue/white/grey professional theme
```

---

## 🚀 Installation & Running

### Prerequisites
- Python 3.9 or higher
- pip

### Steps

```bash
# 1. Navigate to the project directory
cd "CivicSignal AI"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app (models are trained automatically on first launch)
streamlit run app.py
```

The app opens at `http://localhost:8501` in your browser.

> **Note:** On the first launch, `train_if_needed()` runs automatically, trains the
> department classifier on `data/sample_complaints.csv`, and saves `.pkl` files to
> `models/`. Subsequent launches skip training.

### Manual model training (optional)

```bash
python ml/train_model.py
```

---

## 📖 Page Usage Guide

| Page | Description |
|---|---|
| 🏠 Home Dashboard | Live KPI cards + 5 Plotly charts overview |
| 📝 Submit Complaint | Citizen complaint form with AI analysis |
| 📋 All Complaints | Search, filter, view, update status |
| 🔗 Duplicate Groups | Browse complaint clusters with member list |
| 📊 Analytics | Date-filtered charts and summary table |
| ℹ️ About | Project info, tech stack, limitations |

---

## 🤖 ML Pipeline — How It Works

```
Raw complaint text
        │
        ▼
  clean_text()           ← lowercase, remove digits/punctuation,
        │                   NLTK tokenise, remove stopwords
        │
        ├──► TF-IDF vectorisation ──► Cosine Similarity ──► Duplicate detection
        │                              (threshold 0.75;
        │                               ×0.6 penalty for
        │                               different locations)
        │
        └──► TF-IDF + Naive Bayes ──► Department classification
                                        (Road Maintenance, Water Supply, etc.)

Urgency scoring (rule-based, NOT ML):
  emergency keyword hit (+3)  +  safety keyword hit (+2)  +  group size (+1/+2)
  score ≥ 4 → High   |   score ≥ 2 → Medium   |   else → Low
```

---

## 🧪 Test Cases for Duplicate Detection

**Pair 1 — Road Maintenance**
- Complaint A: *"There is a large pothole on the main road near the central market
  causing accidents and damaging vehicles."*
- Complaint B: *"Big pothole found on the main road close to the central market,
  vehicles are getting damaged."*
- Expected: Complaint B flagged as duplicate of A (same location, high text similarity).

**Pair 2 — Water Supply**
- Complaint A: *"The water supply to our colony has been cut for three days and we have
  no drinking water."*
- Complaint B: *"Our residential area has not received water supply for the past three
  days. There is an acute shortage."*
- Expected: Complaint B linked to A's group.

**Pair 3 — Different Locations (should NOT merge)**
- Complaint A: *"Garbage not collected near the park for two weeks, foul smell."*
  (Location: Downtown)
- Complaint B: *"Garbage not collected near the park for two weeks, foul smell."*
  (Location: Suburb)
- Expected: Location penalty (×0.6) reduces similarity below 0.75 → separate groups.

---

## 📚 Viva / FAQ

**Q1: How does duplicate detection work?**
Each complaint description is converted to a TF-IDF vector. The cosine similarity
between the new complaint and every existing complaint is computed. If the similarity
exceeds 0.75 for the same location (or 0.75 after a 0.6 location penalty for
different areas), the new complaint is linked to the existing group rather than
creating a new one.

**Q2: Why use cosine similarity instead of exact string matching?**
Citizens describe the same problem in different words. Cosine similarity on TF-IDF
vectors captures semantic proximity — "pothole on main road" and "big hole on highway"
both have high TF-IDF weight on road-related terms and score similarly.

**Q3: Why Multinomial Naive Bayes for department classification?**
Naive Bayes is well-suited for text classification because it works directly with
word frequency features (TF-IDF counts). It is fast, interpretable, requires little
data to train, and performs well even with the small 60-row training set available here.

**Q4: Why is urgency rule-based and not a trained model?**
A trained model needs labelled examples with correct urgency scores, which are
difficult to obtain. The rule-based approach is transparent, auditable, and
deterministic — a citizen or administrator can understand exactly why a complaint
was scored High. It is explicitly documented as rule-based, not ML, to avoid
misleading evaluators.

**Q5: What are the main limitations?**
The department classifier is trained on only 60 examples; real-world deployments
would need thousands of labelled complaints. Duplicate detection is purely
text-based and misses visually identical problems described with completely different
vocabulary. There is no authentication, so the system is a prototype, not production-ready.

---

## ⚠️ Limitations & Future Scope

### Current Limitations
- Small training dataset (60 rows) → modest classifier accuracy.
- Text-only duplicate detection; no image or location GPS support.
- No user login or role-based access control.
- Rule-based urgency may miss subtle severity cues.

### Future Scope
- Expand training data with real municipal complaint datasets.
- Add image attachments for visual evidence.
- Integrate GPS coordinates for precise location-based deduplication.
- Replace rule-based urgency with a trained regression model.
- Add citizen notification via email/SMS on status updates.
- Deploy on a cloud server with authentication and multi-municipality support.

---

## 📄 License

MIT License — Free to use for educational and research purposes.
