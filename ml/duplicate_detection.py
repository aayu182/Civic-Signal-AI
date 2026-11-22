"""
ml/duplicate_detection.py
--------------------------
Duplicate complaint detection for CivicSignal AI.

Uses TF-IDF vectorisation + cosine similarity to find near-duplicate complaints.
A location penalty of 0.6 is applied when complaints come from different areas,
preventing false groupings across unrelated localities.

No imports from database.py or pages/ — avoids circular dependencies.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.preprocessing import clean_text

# Project root
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SIMILARITY_THRESHOLD = 0.75
LOCATION_PENALTY = 0.6   # multiply score by this when locations differ


class DuplicateDetector:
    """
    Detects duplicate/similar complaints using TF-IDF cosine similarity.

    Workflow
    --------
    1. On construction, load saved TF-IDF vectorizer if present.
    2. find_duplicates(new_text, new_location, existing_df)
       → returns list of matching complaints sorted by similarity score.
    3. After every new complaint is stored, call update_vectorizer(all_texts)
       to keep the vectorizer current.
    """

    def __init__(self):
        self.threshold = SIMILARITY_THRESHOLD
        self.location_penalty = LOCATION_PENALTY
        self.vectorizer_path = os.path.join(_BASE_DIR, 'models', 'tfidf_vectorizer.pkl')
        self.vectorizer = None
        self._load_vectorizer()

    # ── Private ────────────────────────────────────────────────────────────────

    def _load_vectorizer(self):
        """Load a previously saved TF-IDF vectorizer."""
        if os.path.exists(self.vectorizer_path):
            try:
                self.vectorizer = joblib.load(self.vectorizer_path)
            except Exception:
                self.vectorizer = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def find_duplicates(
        self,
        new_complaint_text: str,
        new_location: str,
        existing_complaints_df: pd.DataFrame
    ) -> list:
        """
        Find existing complaints that are similar to the new complaint.

        Parameters
        ----------
        new_complaint_text   : str           Raw description of the new complaint.
        new_location         : str           Location/area of the new complaint.
        existing_complaints_df : pd.DataFrame  All existing complaints from the DB.

        Returns
        -------
        list[dict]
            Sorted (descending score) list of dicts:
            {complaint_id, similarity_score, group_id}
            Only entries with adjusted_score >= threshold are included.
        """
        # Guard: empty dataframe
        if existing_complaints_df is None or len(existing_complaints_df) == 0:
            return []

        # Guard: need a 'description' column
        if 'description' not in existing_complaints_df.columns:
            return []

        # Drop rows with null/empty descriptions
        df = existing_complaints_df.dropna(subset=['description']).copy()
        df = df[df['description'].astype(str).str.strip() != '']
        if len(df) == 0:
            return []

        # Clean texts
        cleaned_new = clean_text(new_complaint_text)
        existing_cleaned = df['description'].apply(lambda x: clean_text(str(x))).tolist()

        # Need at least one existing document
        if not existing_cleaned:
            return []

        corpus = existing_cleaned + [cleaned_new]

        # Vectorise
        try:
            if self.vectorizer is not None:
                # Try transforming with existing vectorizer; fall back to fitting
                try:
                    tfidf_matrix = self.vectorizer.transform(corpus)
                except Exception:
                    temp_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
                    tfidf_matrix = temp_vec.fit_transform(corpus)
            else:
                temp_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
                tfidf_matrix = temp_vec.fit_transform(corpus)
        except Exception:
            return []

        new_vector = tfidf_matrix[-1]            # last entry is the new complaint
        existing_vectors = tfidf_matrix[:-1]     # all other entries

        # Cosine similarity: new vs each existing
        try:
            scores = cosine_similarity(new_vector, existing_vectors)[0]
        except Exception:
            return []

        results = []
        for idx, score in enumerate(scores):
            if score <= 0:
                continue

            # Location penalty
            existing_location = str(df.iloc[idx].get('location', ''))
            if existing_location.strip().lower() != new_location.strip().lower():
                adjusted = float(score) * self.location_penalty
            else:
                adjusted = float(score)

            if adjusted >= self.threshold:
                results.append({
                    'complaint_id': df.iloc[idx]['complaint_id'],
                    'similarity_score': round(adjusted, 4),
                    'group_id': df.iloc[idx].get('group_id', None),
                })

        # Sort descending by similarity score
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        return results

    def update_vectorizer(self, all_texts: list):
        """
        Refit the TF-IDF vectorizer on all current complaint texts and save.

        Parameters
        ----------
        all_texts : list[str]  All complaint descriptions (raw or pre-cleaned).
        """
        if not all_texts:
            return

        os.makedirs(os.path.dirname(self.vectorizer_path), exist_ok=True)
        cleaned = [clean_text(str(t)) for t in all_texts if t and str(t).strip()]
        if not cleaned:
            return

        vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        vec.fit(cleaned)
        self.vectorizer = vec
        joblib.dump(vec, self.vectorizer_path)


if __name__ == '__main__':
    import pandas as pd
    dd = DuplicateDetector()

    # Empty DF should return []
    print("Empty DF test:", dd.find_duplicates('pothole on main road', 'Area A', pd.DataFrame()))

    # With data
    sample_df = pd.DataFrame({
        'complaint_id': ['CMP-001', 'CMP-002'],
        'description': [
            'Large pothole on main road causing accidents',
            'Garbage not collected near the park for two weeks',
        ],
        'location': ['Downtown', 'Suburb'],
        'group_id': ['GRP-001', 'GRP-002'],
    })
    result = dd.find_duplicates(
        'There is a big pothole on the main road near downtown',
        'Downtown',
        sample_df
    )
    print("Similar complaint test:", result)
