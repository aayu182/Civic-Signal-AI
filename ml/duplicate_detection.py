"""
ml/duplicate_detection.py
--------------------------
Duplicate complaint detection for CivicSignal AI.

Uses paraphrase-multilingual-MiniLM-L12-v2 (supports English, Hindi, Hinglish)
for semantic embeddings and cosine similarity.

A location penalty is applied when complaints come from different areas,
preventing false groupings across unrelated localities.

Three outcome categories:
  auto_duplicate   — high confidence (>= AUTO_DUPLICATE_THRESHOLD)
  pending_review   — moderate confidence (>= PENDING_REVIEW_THRESHOLD, < AUTO)
  not_duplicate    — below threshold (not returned in results)

No imports from database.py or pages/ — avoids circular dependencies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# ── Tunable constants ─────────────────────────────────────────────────────────
# Thresholds calibrated for paraphrase-multilingual-MiniLM-L12-v2.
# This model scores ~0.699 for near-paraphrases like "potholes on road" vs
# "large pits on the street", so the base threshold is set to 0.68 rather
# than 0.70 to avoid missing clear semantic duplicates at the boundary.
SIMILARITY_THRESHOLD = 0.68        # Base threshold for duplicate flagging
AUTO_DUPLICATE_THRESHOLD = 0.88    # Above this → auto_duplicate
PENDING_REVIEW_THRESHOLD = 0.68    # Between this and AUTO → pending_review
LOCATION_PENALTY = 0.6             # Multiply score by this if locations differ

# Model identifier — downloaded once to HuggingFace cache on disk
_MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'


class DuplicateDetector:
    """
    Detects duplicate/similar complaints using multilingual Sentence Transformer
    embeddings and cosine similarity with location-awareness.

    Workflow
    --------
    1. On construction the model is loaded once and reused for all calls.
    2. load_embeddings_from_db(db_embeddings) — populate cache from stored embeddings.
    3. find_duplicates(new_text, new_location, existing_df, new_department)
       → list of match dicts sorted by penalised_similarity descending.
    4. After storing a new complaint call add_to_cache(complaint_id, embedding)
       so the next find_duplicates call does not re-encode it.
    """

    def __init__(self):
        self.model = SentenceTransformer(_MODEL_NAME)
        # In-memory embedding cache: {complaint_id: np.ndarray}
        self._cache: dict[str, np.ndarray] = {}

    # ── Encoding ──────────────────────────────────────────────────────────────

    def encode(self, text: str) -> np.ndarray | None:
        """
        Encode text to a float32 embedding. Returns None if text is empty after
        stripping whitespace.
        """
        if not text or not str(text).strip():
            return None
        return self.model.encode(str(text).strip(), convert_to_numpy=True).astype('float32')

    # ── Similarity ────────────────────────────────────────────────────────────

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two 1-D vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    # ── Cache management ──────────────────────────────────────────────────────

    def load_embeddings_from_db(self, db_embeddings: dict) -> None:
        """
        Populate the in-memory cache from pre-computed embeddings retrieved from
        the database (e.g. from get_all_embeddings()).

        Parameters
        ----------
        db_embeddings : dict  {complaint_id: np.ndarray}
        """
        self._cache.update(db_embeddings)

    def add_to_cache(self, complaint_id: str, embedding: np.ndarray) -> None:
        """Store a pre-computed embedding in the cache keyed by complaint_id."""
        self._cache[complaint_id] = embedding

    def get_or_encode(self, complaint_id: str, text: str) -> np.ndarray | None:
        """
        Return cached embedding if available, otherwise encode the text, cache
        the result, and return it.
        """
        if complaint_id in self._cache:
            return self._cache[complaint_id]
        emb = self.encode(text)
        if emb is not None:
            self._cache[complaint_id] = emb
        return emb

    def clear_cache(self) -> None:
        """Wipe the embedding cache. Useful in tests or when resetting state."""
        self._cache.clear()

    # ── Core duplicate detection ──────────────────────────────────────────────

    def find_duplicates(
        self,
        new_text: str,
        new_location: str,
        existing_complaints_df: pd.DataFrame,
        new_department: str = None,
    ) -> list[dict]:
        """
        Find existing complaints semantically similar to the new one.

        Parameters
        ----------
        new_text               : str            Raw description of the new complaint.
        new_location           : str            Location/area of the new complaint.
        existing_complaints_df : pd.DataFrame   Existing complaints; expected columns:
                                                complaint_id, description, location,
                                                department, group_id, created_at.
        new_department         : str | None     Department of the new complaint (optional).

        Returns
        -------
        list[dict]
            Sorted descending by penalised_similarity. Each dict has:
            complaint_id, group_id, raw_similarity, location_match (bool),
            department_match (bool), penalised_similarity, duplicate_status,
            reason (human-readable string).
        """
        # Guard: empty text
        new_embedding = self.encode(new_text)
        if new_embedding is None:
            return []

        # Guard: empty dataframe or missing column
        if existing_complaints_df is None or len(existing_complaints_df) == 0:
            return []
        if 'description' not in existing_complaints_df.columns:
            return []

        df = existing_complaints_df.dropna(subset=['description']).copy()
        df = df[df['description'].astype(str).str.strip() != '']
        if len(df) == 0:
            return []

        results = []
        for _, row in df.iterrows():
            cid = str(row['complaint_id'])
            existing_emb = self.get_or_encode(cid, str(row['description']))
            if existing_emb is None:
                continue

            raw_sim = self.cosine_similarity(new_embedding, existing_emb)

            # Location comparison
            existing_loc = str(row.get('location', '')).strip().lower()
            location_match = (new_location.strip().lower() == existing_loc)

            # Apply location penalty when locations differ
            penalised_sim = raw_sim if location_match else raw_sim * LOCATION_PENALTY

            # Department comparison
            existing_dept = row.get('department', None)
            if new_department and existing_dept:
                department_match = (new_department.strip() == str(existing_dept).strip())
            else:
                department_match = False

            if penalised_sim < PENDING_REVIEW_THRESHOLD:
                continue

            # Determine status
            if penalised_sim >= AUTO_DUPLICATE_THRESHOLD:
                duplicate_status = 'auto_duplicate'
            else:
                duplicate_status = 'pending_review'

            # Build human-readable reason
            loc_str = "Yes" if location_match else "No"
            dept_str = "Yes" if department_match else "No (or unknown)"
            penalty_note = "" if location_match else f" (location penalty ×{LOCATION_PENALTY} applied)"
            reason = (
                f"Semantic similarity: {raw_sim:.2f}{penalty_note}. "
                f"Adjusted similarity: {penalised_sim:.2f}. "
                f"Same location: {loc_str}. "
                f"Same department: {dept_str}. "
                f"Decision: {duplicate_status}."
            )

            results.append({
                'complaint_id': cid,
                'group_id': row.get('group_id', None),
                'raw_similarity': round(raw_sim, 4),
                'location_match': location_match,
                'department_match': department_match,
                'penalised_similarity': round(penalised_sim, 4),
                'duplicate_status': duplicate_status,
                'reason': reason,
            })

        results.sort(key=lambda x: x['penalised_similarity'], reverse=True)
        return results

    # ── Threshold evaluation ──────────────────────────────────────────────────

    def evaluate_thresholds(self, labelled_data: list[dict]) -> dict:
        """
        Evaluate precision, recall and F1 at multiple thresholds.

        Parameters
        ----------
        labelled_data : list[dict]
            Each dict must have: text1, text2, location1, location2, is_duplicate (bool).

        Returns
        -------
        dict  {threshold: {precision, recall, f1, tp, fp, tn, fn}}
        """
        thresholds = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
        results = {}

        # Pre-encode all pairs
        pairs = []
        for item in labelled_data:
            emb1 = self.encode(item['text1'])
            emb2 = self.encode(item['text2'])
            if emb1 is None or emb2 is None:
                continue
            raw_sim = self.cosine_similarity(emb1, emb2)
            loc_match = (
                str(item.get('location1', '')).strip().lower() ==
                str(item.get('location2', '')).strip().lower()
            )
            penalised = raw_sim if loc_match else raw_sim * LOCATION_PENALTY
            pairs.append({
                'penalised': penalised,
                'is_duplicate': bool(item['is_duplicate']),
            })

        for threshold in thresholds:
            tp = fp = tn = fn = 0
            for pair in pairs:
                predicted = pair['penalised'] >= threshold
                actual = pair['is_duplicate']
                if predicted and actual:
                    tp += 1
                elif predicted and not actual:
                    fp += 1
                elif not predicted and not actual:
                    tn += 1
                else:
                    fn += 1

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0 else 0.0
            )
            results[threshold] = {
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'f1': round(f1, 4),
                'tp': tp,
                'fp': fp,
                'tn': tn,
                'fn': fn,
            }

        return results


# ── Explainability helper ─────────────────────────────────────────────────────

def explain_duplicate(result_dict: dict) -> str:
    """
    Return a human-readable explanation for a duplicate detection result.

    Parameters
    ----------
    result_dict : dict  One entry from find_duplicates() output.

    Returns
    -------
    str  Formatted explanation string.
    """
    sim = result_dict.get('penalised_similarity', 0.0)
    raw = result_dict.get('raw_similarity', sim)
    loc = "Yes" if result_dict.get('location_match') else "No"
    dept = "Yes" if result_dict.get('department_match') else "No"
    status = result_dict.get('duplicate_status', 'unknown')

    if sim >= 0.88:
        sim_label = "very high"
    elif sim >= 0.80:
        sim_label = "high"
    elif sim >= 0.70:
        sim_label = "moderate"
    else:
        sim_label = "low"

    if status == 'auto_duplicate':
        decision_text = "auto_duplicate — complaints are very likely describing the same incident."
    elif status == 'pending_review':
        decision_text = "pending_review — complaints may describe the same incident; admin review recommended."
    else:
        decision_text = f"{status}."

    location_note = ""
    if not result_dict.get('location_match'):
        penalty = result_dict.get('raw_similarity', sim)
        location_note = (
            f" Raw similarity was {raw:.2f}; location penalty applied "
            f"(×{LOCATION_PENALTY}) → adjusted to {sim:.2f}."
        )

    return (
        f"Semantic similarity: {sim:.2f} ({sim_label}).{location_note} "
        f"Same location: {loc}. Same department: {dept}. "
        f"Decision: {decision_text}"
    )


if __name__ == '__main__':
    dd = DuplicateDetector()

    sample_df = pd.DataFrame({
        'complaint_id': ['CMP-001', 'CMP-002'],
        'description': [
            'Large pothole on main road causing accidents',
            'Garbage not collected near the park for two weeks',
        ],
        'location': ['Downtown', 'Suburb'],
        'department': ['Road Maintenance', 'Sanitation Department'],
        'group_id': ['GRP-001', 'GRP-002'],
    })

    result = dd.find_duplicates(
        'There is a big pothole on the main road near downtown',
        'Downtown',
        sample_df,
        new_department='Road Maintenance',
    )
    print("Similar complaint test:", result)
    if result:
        print("Explanation:", explain_duplicate(result[0]))
