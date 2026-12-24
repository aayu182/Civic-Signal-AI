"""
ml/semantic_grouping.py
Two-level semantic grouping for CivicSignal AI.
  Level A: Issue Category Grouping (by problem type, any location)
  Level B: Duplicate Incident Grouping (delegated to DuplicateDetector)
"""
import numpy as np
from typing import Optional
import pandas as pd

ISSUE_CATEGORIES = {
    'Road & Pothole': ['pothole', 'road damage', 'pit', 'road surface', 'gaddha', 'sadak', 'crack'],
    'Garbage & Waste': ['garbage', 'waste', 'litter', 'kachra', 'trash', 'dump'],
    'Water Supply': ['water', 'pipe', 'leakage', 'paani', 'pipeline', 'burst', 'supply'],
    'Electricity': ['electricity', 'light', 'wire', 'power', 'bijli', 'electric'],
    'Drainage': ['drain', 'sewer', 'flood', 'nali', 'overflow', 'sewage'],
    'Public Safety': ['accident', 'manhole', 'unsafe', 'danger', 'hazard', 'emergency'],
    'Sanitation': ['sanitation', 'toilet', 'cleaning', 'hygiene', 'safai'],
    'Other': []
}

class IssueCategoryGrouper:
    def __init__(self, model=None):
        # Accept an optional pre-loaded SentenceTransformer model to avoid reloading
        if model is not None:
            self.model = model
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.centroids = {}
        self.build_category_centroids()

    def build_category_centroids(self):
        """Encode keyword phrases per category and average them into centroid vectors."""
        for category, keywords in ISSUE_CATEGORIES.items():
            if not keywords:
                self.centroids[category] = None
            else:
                vecs = self.model.encode(keywords, convert_to_numpy=True)
                self.centroids[category] = vecs.mean(axis=0)

    def classify_category(self, text: str, threshold: float = 0.35):
        """Return (category_name, confidence_score). Falls back to 'Other' if below threshold."""
        if not text or not text.strip():
            return ('Other', 0.0)
        vec = self.model.encode([text], convert_to_numpy=True)[0]
        best_cat = 'Other'
        best_score = 0.0
        for cat, centroid in self.centroids.items():
            if centroid is None:
                continue
            # cosine similarity
            norm_vec = np.linalg.norm(vec)
            norm_cen = np.linalg.norm(centroid)
            if norm_vec == 0 or norm_cen == 0:
                continue
            score = float(np.dot(vec, centroid) / (norm_vec * norm_cen))
            if score > best_score:
                best_score = score
                best_cat = cat
        if best_score < threshold:
            return ('Other', best_score)
        return (best_cat, best_score)

    def get_all_category_counts(self, complaints_df: pd.DataFrame) -> dict:
        """Return {category: count} from a DataFrame that already has a 'category' column.
        If column is missing, classify on the fly."""
        if complaints_df is None or len(complaints_df) == 0:
            return {cat: 0 for cat in ISSUE_CATEGORIES}
        if 'category' in complaints_df.columns:
            counts = complaints_df['category'].value_counts().to_dict()
        else:
            counts = {}
            for _, row in complaints_df.iterrows():
                desc = str(row.get('description', ''))
                cat, _ = self.classify_category(desc)
                counts[cat] = counts.get(cat, 0) + 1
        # Ensure all categories present
        for cat in ISSUE_CATEGORIES:
            if cat not in counts:
                counts[cat] = 0
        return counts


def cluster_complaints_dbscan(complaints_df: pd.DataFrame, embeddings_dict: dict,
                               eps: float = 0.3, min_samples: int = 2) -> pd.DataFrame:
    """Use DBSCAN on embeddings to find natural clusters.
    Returns complaints_df with a 'cluster_label' column added.
    Only runs if len(complaints_df) >= 5; otherwise returns df unchanged."""
    if complaints_df is None or len(complaints_df) < 5:
        return complaints_df
    try:
        from sklearn.cluster import DBSCAN
        ids = list(complaints_df['complaint_id'])
        vecs = [embeddings_dict.get(cid) for cid in ids if embeddings_dict.get(cid) is not None]
        valid_ids = [cid for cid in ids if embeddings_dict.get(cid) is not None]
        if len(vecs) < 5:
            return complaints_df
        X = np.array(vecs)
        # Normalize
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1
        X = X / norms
        # 1 - cosine_similarity as distance
        from sklearn.metrics.pairwise import cosine_distances
        dist_matrix = cosine_distances(X)
        db = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
        labels = db.fit_predict(dist_matrix)
        label_map = dict(zip(valid_ids, labels))
        complaints_df = complaints_df.copy()
        complaints_df['cluster_label'] = complaints_df['complaint_id'].map(label_map).fillna(-1).astype(int)
        return complaints_df
    except Exception as e:
        print(f'DBSCAN clustering failed: {e}')
        return complaints_df
