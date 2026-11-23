"""
Diagnostic test for submit_complaint blank page bug.
Run from project root: python diag_test.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

results = []

def check(label, fn):
    try:
        fn()
        results.append(f"PASS: {label}")
    except Exception as e:
        results.append(f"FAIL: {label} — {type(e).__name__}: {e}")

# 1. database imports
def t1():
    from database import add_complaint, get_all_complaints, update_group_count, add_group, get_group_by_id, update_group_urgency, init_db
    init_db()
check("database imports + init_db()", t1)

# 2. preprocessing
def t2():
    from ml.preprocessing import clean_text
    result = clean_text("pothole on the main road causing accidents")
    assert isinstance(result, str) and len(result) > 0, f"empty result: {result!r}"
check("ml.preprocessing.clean_text()", t2)

# 3. department_classifier
def t3():
    from ml.department_classifier import DepartmentClassifier, DEPARTMENTS
    dc = DepartmentClassifier()
    pred = dc.predict("large pothole on main road")
    assert pred in DEPARTMENTS, f"unexpected dept: {pred!r}"
check("DepartmentClassifier().predict()", t3)

# 4. duplicate_detection
def t4():
    import pandas as pd
    from ml.duplicate_detection import DuplicateDetector
    dd = DuplicateDetector()
    df = pd.DataFrame({'complaint_id': [], 'description': [], 'location': [], 'group_id': []})
    matches = dd.find_duplicates("pothole on road", "Downtown", df)
    assert isinstance(matches, list)
check("DuplicateDetector().find_duplicates() on empty df", t4)

# 5. urgency_prediction
def t5():
    from ml.urgency_prediction import predict_urgency
    urgency, score = predict_urgency("dangerous pothole on the road", 1)
    assert urgency in ('High', 'Medium', 'Low'), f"unexpected: {urgency!r}"
check("predict_urgency()", t5)

# 6. Full module import
def t6():
    import pages.submit_complaint
    assert hasattr(pages.submit_complaint, 'show_page'), "show_page not found"
check("import pages.submit_complaint and show_page exists", t6)

# Print all results
for r in results:
    print(r)

failures = [r for r in results if r.startswith("FAIL")]
if failures:
    print(f"\n{len(failures)} FAILURE(S) FOUND — these are the root cause candidates.")
    sys.exit(1)
else:
    print("\nAll checks PASSED — issue is likely in Streamlit rendering context.")
