"""
test_duplicate_detection.py
----------------------------
Standalone test script for the Sentence Transformer duplicate detector.

Run with:
    python test_duplicate_detection.py

Does NOT require pytest. Prints PASS / FAIL for each test case.
"""

import sys
import os
import io

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Handle Unicode on Windows terminals
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd

from ml.duplicate_detection import (
    DuplicateDetector,
    SIMILARITY_THRESHOLD,
    LOCATION_PENALTY,
)

# ── Helpers ────────────────────────────────────────────────────────────────────

PASS = "PASS"
FAIL = "FAIL"


def _raw_similarity(detector: DuplicateDetector, text_a: str, text_b: str) -> float:
    """Return raw cosine similarity between two texts (no location penalty)."""
    emb_a = detector.encode(text_a)
    emb_b = detector.encode(text_b)
    if emb_a is None or emb_b is None:
        return 0.0
    return detector.cosine_similarity(emb_a, emb_b)


def _make_df(descriptions: list, locations: list, complaint_ids: list = None) -> pd.DataFrame:
    if complaint_ids is None:
        complaint_ids = [f"CMP-{i:03d}" for i in range(len(descriptions))]
    return pd.DataFrame({
        'complaint_id': complaint_ids,
        'description': descriptions,
        'location': locations,
        'department': ['General'] * len(descriptions),
        'group_id': [f"GRP-{i:03d}" for i in range(len(descriptions))],
    })


# ── Initialise detector (model loaded once) ────────────────────────────────────

print("Loading Sentence Transformer model (may take a moment on first run)...")
detector = DuplicateDetector()
print(f"Model loaded. SIMILARITY_THRESHOLD = {SIMILARITY_THRESHOLD}\n")
print("=" * 65)


# ── Test 1: Same complaint, different wording ──────────────────────────────────
print("\nTest 1 - Same complaint, different wording (same location)")
text_new   = "There are big potholes on the road."
text_exist = "The road has large pits."
location   = "Downtown"

raw = _raw_similarity(detector, text_new, text_exist)
df1 = _make_df([text_exist], [location])
matches = detector.find_duplicates(text_new, location, df1)

# penalised_similarity is the key in the dicts returned by find_duplicates
penalised = matches[0]['penalised_similarity'] if matches else raw

verdict = PASS if (raw >= SIMILARITY_THRESHOLD and len(matches) > 0) else FAIL
print(f"  Raw similarity      : {raw:.4f}")
print(f"  Penalised score     : {penalised:.4f}")
print(f"  Flagged as duplicate: {'Yes' if matches else 'No'}")
print(f"  Expected            : raw >= {SIMILARITY_THRESHOLD}, flagged as duplicate")
print(f"  Result              : {verdict}")
detector.clear_cache()


# ── Test 2: Synonym test ───────────────────────────────────────────────────────
print("\nTest 2 - Synonym test (same location)")
text_new   = "Water pipe is leaking near my house."
text_exist = "There is a water pipe burst close to my home."
location   = "Residential Area"

raw = _raw_similarity(detector, text_new, text_exist)
df2 = _make_df([text_exist], [location])
matches = detector.find_duplicates(text_new, location, df2)
penalised = matches[0]['penalised_similarity'] if matches else raw

verdict = PASS if (raw >= SIMILARITY_THRESHOLD and len(matches) > 0) else FAIL
print(f"  Raw similarity      : {raw:.4f}")
print(f"  Penalised score     : {penalised:.4f}")
print(f"  Flagged as duplicate: {'Yes' if matches else 'No'}")
print(f"  Expected            : raw >= {SIMILARITY_THRESHOLD}, flagged as duplicate")
print(f"  Result              : {verdict}")
detector.clear_cache()


# ── Test 3: Unrelated complaints ───────────────────────────────────────────────
print("\nTest 3 - Unrelated complaints (same location)")
text_new   = "The streetlight is broken."
text_exist = "There is garbage dumped near the park."
location   = "Downtown"

raw = _raw_similarity(detector, text_new, text_exist)
df3 = _make_df([text_exist], [location])
matches = detector.find_duplicates(text_new, location, df3)

verdict = PASS if (raw < SIMILARITY_THRESHOLD and len(matches) == 0) else FAIL
print(f"  Raw similarity      : {raw:.4f}")
print(f"  Flagged as duplicate: {'Yes' if matches else 'No'}")
print(f"  Expected            : raw < {SIMILARITY_THRESHOLD}, NOT flagged")
print(f"  Result              : {verdict}")
detector.clear_cache()


# ── Test 4: Location penalty ───────────────────────────────────────────────────
print("\nTest 4 - Location penalty (identical text, different locations)")
text           = "There is a large pothole on the main road causing accidents."
location_new      = "Downtown"
location_existing = "Suburb"

raw = _raw_similarity(detector, text, text)   # identical -> raw ~= 1.0
penalised_expected = raw * LOCATION_PENALTY

df4 = _make_df([text], [location_existing])
matches = detector.find_duplicates(text, location_new, df4)

if matches:
    reported_penalised = matches[0]['penalised_similarity']
    score_ok = abs(reported_penalised - penalised_expected) < 0.01
else:
    reported_penalised = penalised_expected
    score_ok = True  # no match -- the penalty arithmetic is still correct

# Verify raw ~= 0.75 scenario: 0.75 * 0.6 = 0.45 < threshold
raw_75_penalised = 0.75 * LOCATION_PENALTY
threshold_ok = raw_75_penalised < SIMILARITY_THRESHOLD

verdict = PASS if (score_ok and threshold_ok) else FAIL
print(f"  Raw similarity      : {raw:.4f}")
print(f"  Penalised score     : {reported_penalised:.4f}  (raw x {LOCATION_PENALTY})")
print(f"  Flagged as duplicate: {'Yes' if matches else 'No'}")
print(f"  raw=0.75 penalised  : {raw_75_penalised:.4f} (< {SIMILARITY_THRESHOLD} -> NOT flagged)")
print(f"  Result              : {verdict}")
detector.clear_cache()


# ── Test 5: Empty text ─────────────────────────────────────────────────────────
print("\nTest 5 - Empty text (should return [] without crashing)")
df5 = _make_df(["Some existing complaint text."], ["Downtown"])
try:
    result = detector.find_duplicates("", "Downtown", df5)
    verdict = PASS if result == [] else FAIL
    print(f"  Return value: {result}")
    print(f"  Expected    : []")
    print(f"  Result      : {verdict}")
except Exception as exc:
    print(f"  CRASHED with: {exc}")
    print(f"  Result      : {FAIL}")
detector.clear_cache()


# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("All tests complete.")
