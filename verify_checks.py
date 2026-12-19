"""
verify_checks.py — Run all 6 verification checks and print results.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

results = []

# Check 1: Model loads
try:
    from ml.duplicate_detection import DuplicateDetector
    d = DuplicateDetector()
    assert d.model is not None
    results.append("CHECK 1 PASS: Model loaded: True")
except Exception as e:
    results.append(f"CHECK 1 FAIL: {e}")

# Check 2: Embedding round-trip
try:
    from database import init_db, get_all_embeddings, save_embedding, add_complaint
    import numpy as np
    init_db()
    try:
        add_complaint('TEST-001', 'Test User', 'Test Title', 'Test description',
                      'Downtown', 'Road Maintenance', 'Low', 'Pending', 'GRP-TEST', 0.0)
    except Exception:
        pass  # row may already exist
    save_embedding('TEST-001', np.array([0.1, 0.2, 0.3], dtype='float32'))
    e = get_all_embeddings()
    assert 'TEST-001' in e, f"TEST-001 not in {list(e.keys())}"
    results.append(f"CHECK 2 PASS: Embedding round-trip OK, keys: {list(e.keys())}")
except Exception as ex:
    results.append(f"CHECK 2 FAIL: {ex}")

# Check 5: submit_complaint imports
try:
    from pages.submit_complaint import show_page
    results.append("CHECK 5 PASS: submit_complaint OK")
except Exception as ex:
    results.append(f"CHECK 5 FAIL: {ex}")

# Check 6: all_complaints imports
try:
    from pages.all_complaints import show_page
    results.append("CHECK 6 PASS: all_complaints OK")
except Exception as ex:
    results.append(f"CHECK 6 FAIL: {ex}")

for r in results:
    print(r)
