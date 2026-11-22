"""
ml/department_classifier.py
---------------------------
Department classifier for CivicSignal AI.

Uses a TF-IDF + Multinomial Naive Bayes pipeline trained on sample complaint data.
Falls back to keyword-based classification when the trained model is not yet available.

No imports from database.py or pages/ — avoids circular dependencies.
"""

import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Project root is two levels up from this file (ml/department_classifier.py)
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Keyword fallback mapping (documented) ─────────────────────────────────────
# road/pothole/pavement/bridge/highway/traffic  → Road Maintenance
# water/pipe/tap/supply/tank/borewell/pump      → Water Supply
# electric/power/light/wire/transformer/outage  → Electricity Department
# garbage/waste/trash/sanitation/clean/litter   → Sanitation Department
# drain/flood/sewer/waterlogging/overflow/gutter→ Drainage Department
# crime/theft/assault/security/police/accident  → Public Safety Department
# Default fallback                              → Sanitation Department

KEYWORD_MAP = {
    'Road Maintenance': [
        'road', 'pothole', 'street', 'pavement', 'bridge', 'highway',
        'traffic', 'asphalt', 'footpath', 'tarmac', 'signal', 'divider',
        'median', 'kerb', 'curbstone'
    ],
    'Water Supply': [
        'water', 'pipe', 'tap', 'supply', 'tank', 'borewell', 'pump',
        'drinking', 'contaminated', 'muddy', 'sewage', 'pipeline', 'valve',
        'leakage', 'pressure'
    ],
    'Electricity Department': [
        'electricity', 'power', 'light', 'wire', 'transformer', 'outage',
        'voltage', 'electric', 'streetlight', 'sparking', 'meter', 'cut',
        'tripping', 'fluctuation', 'pole'
    ],
    'Sanitation Department': [
        'garbage', 'waste', 'trash', 'sanitation', 'clean', 'litter',
        'dustbin', 'rubbish', 'filth', 'hygiene', 'stench', 'smell',
        'disposal', 'sweeping', 'bins'
    ],
    'Drainage Department': [
        'drain', 'sewage', 'sewer', 'flood', 'waterlogging', 'overflow',
        'gutter', 'stagnant', 'blocked drain', 'drainage', 'manhole',
        'clog', 'pooling', 'inundated', 'submerged'
    ],
    'Public Safety Department': [
        'crime', 'theft', 'assault', 'security', 'police', 'accident',
        'street light', 'dark', 'robbery', 'harassment', 'danger', 'safety',
        'cctv', 'patrol', 'violence'
    ],
}

DEPARTMENTS = list(KEYWORD_MAP.keys())
DEFAULT_DEPARTMENT = 'Sanitation Department'


class DepartmentClassifier:
    """
    Classifies complaint text into one of six municipal departments.

    Training saves two artefacts to models/:
        department_model.pkl  — trained Pipeline (TfidfVectorizer + MultinomialNB)
        dept_tfidf.pkl        — the fitted TfidfVectorizer (kept separately for
                               compatibility with duplicate_detection.py)

    Prediction path:
        1. If model is loaded → use pipeline.predict()
        2. Else → keyword fallback (_keyword_fallback)
    """

    def __init__(self):
        self.departments = DEPARTMENTS
        self.model_path = os.path.join(_BASE_DIR, 'models', 'department_model.pkl')
        self.tfidf_path = os.path.join(_BASE_DIR, 'models', 'dept_tfidf.pkl')
        self.model = None
        self._load_model()

    # ── Private helpers ────────────────────────────────────────────────────────

    def _load_model(self):
        """Load saved pipeline if it exists."""
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
            except Exception:
                self.model = None

    def _keyword_fallback(self, text: str) -> str:
        """
        Return department based on keyword matching.
        Counts how many keywords from each department appear in the text,
        returns the department with the highest count.
        Default: Sanitation Department.
        """
        text_lower = text.lower()
        scores = {dept: 0 for dept in DEPARTMENTS}
        for dept, keywords in KEYWORD_MAP.items():
            for kw in keywords:
                if kw in text_lower:
                    scores[dept] += 1
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else DEFAULT_DEPARTMENT

    # ── Public API ─────────────────────────────────────────────────────────────

    def train(self, texts: list, labels: list):
        """
        Train a TF-IDF + Multinomial Naive Bayes pipeline and save artefacts.

        Parameters
        ----------
        texts  : list[str]  Cleaned complaint descriptions.
        labels : list[str]  Corresponding department labels.
        """
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True
            )),
            ('clf', MultinomialNB(alpha=0.5)),
        ])

        pipeline.fit(texts, labels)
        self.model = pipeline

        # Save full pipeline
        joblib.dump(pipeline, self.model_path)

        # Save vectorizer separately (used by duplicate_detection if needed)
        joblib.dump(pipeline.named_steps['tfidf'], self.tfidf_path)

        print(f"[DepartmentClassifier] Model saved to {self.model_path}")

    def predict(self, text: str) -> str:
        """
        Predict the department for a complaint description.

        Falls back to keyword matching if model is not trained yet.

        Parameters
        ----------
        text : str  Raw or cleaned complaint description.

        Returns
        -------
        str  Department name.
        """
        if not text or not text.strip():
            return DEFAULT_DEPARTMENT

        if self.model is not None:
            try:
                return self.model.predict([text])[0]
            except Exception:
                pass

        return self._keyword_fallback(text)

    def get_confidence(self, text: str) -> dict:
        """
        Return confidence scores for all departments.

        Parameters
        ----------
        text : str  Raw or cleaned complaint description.

        Returns
        -------
        dict  {department_name: probability}  (probabilities sum to 1.0)
        """
        if self.model is not None:
            try:
                probs = self.model.predict_proba([text])[0]
                classes = self.model.classes_
                return {cls: float(prob) for cls, prob in zip(classes, probs)}
            except Exception:
                pass

        # Fallback: assign 1.0 to best keyword match, 0.0 to rest
        best = self._keyword_fallback(text)
        return {dept: (1.0 if dept == best else 0.0) for dept in DEPARTMENTS}


if __name__ == '__main__':
    dc = DepartmentClassifier()
    tests = [
        'water pipe broken and leaking heavily near the main road',
        'pothole on highway causing accidents',
        'garbage not collected for two weeks, foul smell everywhere',
        'power outage since last night, transformer sparking',
        'drain overflowing causing waterlogging in the street',
        'theft reported near the park at night, no street lights',
    ]
    for t in tests:
        print(f"  {t[:50]!r:52} → {dc.predict(t)}")
