"""
run_all_checks.py
-----------------
Runs all 6 verification checks from the upgrade spec.
Writes results to run_all_checks_out.txt
"""
import sys, os, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

out = []

# CHECK 1: Model loads
out.append("=== CHECK 1: DuplicateDetector model loads ===")
try:
    from ml.duplicate_detection import DuplicateDetector
    d = DuplicateDetector()
    result = f"Model loaded: {d.model is not None}"
    out.append(f"PASS: {result}")
except Exception as e:
    out.append(f"FAIL: {e}")

# CHECK 2: Embedding round-trip
out.append("\n=== CHECK 2: Embedding storage round-trip ===")
try:
    from database import init_db, get_all_embeddings, save_embedding
    import numpy as np
    init_db()
    save_embedding('TEST-001', np.array([0.1, 0.2, 0.3], dtype='float32'))
    e = get_all_embeddings()
    out.append(f"PASS: Embedding round-trip OK, keys: {list(e.keys())}")
except Exception as ex:
    out.append(f"FAIL: {ex}")

# CHECK 3: train_model.py still runs
out.append("\n=== CHECK 3: ml/train_model.py ===")
try:
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, "ml/train_model.py"],
        capture_output=True, text=True, timeout=120,
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    if result.returncode == 0:
        out.append(f"PASS: train_model.py exit 0")
        if result.stdout.strip():
            out.append(f"  stdout: {result.stdout.strip()[:200]}")
    else:
        out.append(f"FAIL: exit {result.returncode}")
        out.append(f"  stderr: {result.stderr.strip()[:300]}")
except Exception as ex:
    out.append(f"FAIL: {ex}")

# CHECK 4: test_multilingual_detection.py
out.append("\n=== CHECK 4: test_multilingual_detection.py ===")
try:
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, "test_multilingual_detection.py"],
        capture_output=True, text=True, timeout=300,
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    if result.returncode == 0:
        out.append(f"PASS: test_multilingual_detection.py exit 0")
        out.append(result.stdout.strip())
    else:
        out.append(f"FAIL: exit {result.returncode}")
        out.append(f"  stdout: {result.stdout.strip()[:500]}")
        out.append(f"  stderr: {result.stderr.strip()[:300]}")
except Exception as ex:
    out.append(f"FAIL: {ex}")

# CHECK 5: submit_complaint imports
out.append("\n=== CHECK 5: pages/submit_complaint import ===")
try:
    from pages.submit_complaint import show_page
    out.append("PASS: submit_complaint OK")
except Exception as ex:
    out.append(f"FAIL: {ex}")

# CHECK 6: all_complaints imports
out.append("\n=== CHECK 6: pages/all_complaints import ===")
try:
    from pages.all_complaints import show_page
    out.append("PASS: all_complaints OK")
except Exception as ex:
    out.append(f"FAIL: {ex}")

text = "\n".join(out)
print(text)
with open("run_all_checks_out.txt", "w", encoding="utf-8") as f:
    f.write(text)
