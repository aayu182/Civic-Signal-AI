"""
ml/train_model.py
-----------------
Training script for CivicSignal AI ML models.

Trains the department classifier (TF-IDF + Multinomial Naive Bayes) on the
sample complaints CSV, evaluates it, and saves the artefacts to models/.

NOTE: The duplicate-detection TF-IDF vectorizer (tfidf_vectorizer.pkl) has been
removed. Duplicate detection now uses Sentence Transformers (all-MiniLM-L6-v2)
which loads from the HuggingFace on-disk cache automatically — no pkl needed.

Usage
-----
  python ml/train_model.py          # from project root — trains and saves models
  import train_model; train_model.train_if_needed()  # called by app.py on startup
"""

import os
import sys

# Ensure project root is on sys.path so sibling packages resolve correctly
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from ml.preprocessing import clean_text
from ml.department_classifier import DepartmentClassifier

_DATA_PATH = os.path.join(_BASE_DIR, 'data', 'sample_complaints.csv')
_MODEL_PATH = os.path.join(_BASE_DIR, 'models', 'department_model.pkl')


def test_semantic_grouper() -> None:
    """
    Import IssueCategoryGrouper, build category centroids, and print their shapes.
    """
    print("\n[train_model] -- Semantic Grouper Test -----------------------------------")
    from ml.semantic_grouping import IssueCategoryGrouper
    grouper = IssueCategoryGrouper()
    print("[train_model] IssueCategoryGrouper initialised. Category centroids:")
    for category, centroid in grouper.centroids.items():
        if centroid is not None:
            print(f"  {category:25s}  shape={centroid.shape}  norm={float(__import__('numpy').linalg.norm(centroid)):.4f}")
        else:
            print(f"  {category:25s}  (no keywords — centroid skipped)")
    print("[train_model] Category centroid build: OK")


def test_urgency_prediction() -> None:
    """
    Import predict_urgency and run it on 5 sample complaint texts.
    """
    print("\n[train_model] -- Urgency Prediction Test -----------------------------------")
    from ml.urgency_prediction import predict_urgency

    samples = [
        'Fallen electric wire on main road near school',
        'Large pothole causing accidents on highway',
        'Garbage accumulation near residential area',
        'Minor road crack in park',
        'Paani pipeline burst ho gayi sadak par',
    ]

    for text in samples:
        level, confidence, explanation = predict_urgency(text)
        print(f"\n  Text      : {text}")
        print(f"  Urgency   : {level}  (confidence={confidence:.2f})")
        print(f"  Reason    : {explanation}")

    print("\n[train_model] Urgency prediction test: OK")


def train_models() -> None:
    """
    Load sample data, train the department classifier, evaluate it, and save it.
    """
    print("[train_model] Loading sample data …")
    if not os.path.exists(_DATA_PATH):
        print(f"[train_model] ERROR: Sample data not found at {_DATA_PATH}")
        return

    df = pd.read_csv(_DATA_PATH)
    df = df.dropna(subset=['description', 'department'])
    df = df[df['description'].str.strip() != '']
    df = df[df['department'].str.strip() != '']

    if len(df) < 10:
        print("[train_model] ERROR: Not enough data rows to train (< 10).")
        return

    print(f"[train_model] Loaded {len(df)} rows across {df['department'].nunique()} departments.")

    # Clean texts
    df['cleaned'] = df['description'].apply(clean_text)

    X = df['cleaned'].tolist()
    y = df['department'].tolist()

    # 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"[train_model] Training on {len(X_train)} samples, evaluating on {len(X_test)} …")

    # Train department classifier
    classifier = DepartmentClassifier()
    classifier.train(X_train, y_train)

    # Evaluate
    y_pred = [classifier.predict(text) for text in X_test]
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[train_model] Test Accuracy: {acc:.2%}")
    print("\n[train_model] Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("[train_model] Models saved to models/")
    print("[train_model] Training complete.")


def train_if_needed() -> None:
    """
    Train models only when the department model .pkl is absent.
    Called by app.py on every startup — avoids re-training on every launch.
    """
    if os.path.exists(_MODEL_PATH):
        print("[train_model] Models already exist, skipping training.")
        return
    print("[train_model] Models not found — running initial training …")
    train_models()


if __name__ == '__main__':
    test_semantic_grouper()
    test_urgency_prediction()
    train_models()
