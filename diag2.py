"""Minimal sequential import probe — each step writes to file immediately."""
import sys, os
sys.path.insert(0, r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI")

LOG = r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\diag2_out.txt"

def log(msg):
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')
    print(msg, flush=True)

log("START")

try:
    import sqlite3
    log("PASS: sqlite3")
except Exception as e:
    log(f"FAIL: sqlite3: {e}")

try:
    import pandas as pd
    log("PASS: pandas")
except Exception as e:
    log(f"FAIL: pandas: {e}")

try:
    import nltk
    log("PASS: nltk imported")
except Exception as e:
    log(f"FAIL: nltk: {e}")

try:
    from nltk.corpus import stopwords
    log("PASS: nltk.corpus.stopwords imported")
except Exception as e:
    log(f"FAIL: nltk.corpus.stopwords: {e}")

try:
    sw = set(stopwords.words('english'))
    log(f"PASS: stopwords.words() returned {len(sw)} words")
except Exception as e:
    log(f"FAIL: stopwords.words(): {e}")

try:
    from nltk.tokenize import word_tokenize
    log("PASS: word_tokenize imported")
except Exception as e:
    log(f"FAIL: word_tokenize: {e}")

try:
    tokens = word_tokenize("pothole on the road")
    log(f"PASS: word_tokenize() returned {tokens}")
except Exception as e:
    log(f"FAIL: word_tokenize(): {e}")

try:
    from ml.preprocessing import clean_text
    log("PASS: ml.preprocessing.clean_text imported")
except Exception as e:
    log(f"FAIL: ml.preprocessing: {e}")

try:
    result = clean_text("large pothole on main road causing accidents")
    log(f"PASS: clean_text() = {result!r}")
except Exception as e:
    log(f"FAIL: clean_text(): {e}")

try:
    from database import init_db
    log("PASS: database.init_db imported")
except Exception as e:
    log(f"FAIL: database: {e}")

try:
    init_db()
    log("PASS: init_db() ran")
except Exception as e:
    log(f"FAIL: init_db(): {e}")

try:
    from ml.department_classifier import DepartmentClassifier, DEPARTMENTS
    log("PASS: DepartmentClassifier imported")
except Exception as e:
    log(f"FAIL: DepartmentClassifier: {e}")

try:
    dc = DepartmentClassifier()
    pred = dc.predict("large pothole on main road")
    log(f"PASS: DepartmentClassifier.predict() = {pred!r}")
except Exception as e:
    log(f"FAIL: DepartmentClassifier.predict(): {e}")

try:
    from ml.duplicate_detection import DuplicateDetector
    log("PASS: DuplicateDetector imported")
except Exception as e:
    log(f"FAIL: DuplicateDetector: {e}")

try:
    from ml.urgency_prediction import predict_urgency
    u, s = predict_urgency("dangerous pothole", 1)
    log(f"PASS: predict_urgency() = {u!r}, {s}")
except Exception as e:
    log(f"FAIL: predict_urgency(): {e}")

try:
    import pages.submit_complaint
    log("PASS: pages.submit_complaint imported")
except Exception as e:
    log(f"FAIL: pages.submit_complaint: {e}")

log("DONE")
