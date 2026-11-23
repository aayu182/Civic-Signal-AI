"""Run the post-build verification checks."""
import subprocess, sys

checks = [
    ("database.py", ["python", "database.py"]),
    ("DuplicateDetector import", ["python", "-c",
        "from ml.duplicate_detection import DuplicateDetector; d=DuplicateDetector(); print('DuplicateDetector OK')"]),
    ("DepartmentClassifier predict", ["python", "-c",
        "from ml.department_classifier import DepartmentClassifier; d=DepartmentClassifier(); print(d.predict('water pipe broken leaking'))"]),
    ("app.py import syntax", ["python", "-c",
        "import ast, sys; ast.parse(open('app.py', encoding='utf-8').read()); print('Syntax OK')"]),
    ("pages.submit_complaint import", ["python", "-c", "import pages.submit_complaint; print('submit_complaint OK')"]),
    ("pages.all_complaints import", ["python", "-c", "import pages.all_complaints; print('all_complaints OK')"]),
    ("pages.issue_groups import", ["python", "-c", "import pages.issue_groups; print('issue_groups OK')"]),
    ("pages.analytics import", ["python", "-c", "import pages.analytics; print('analytics OK')"]),
    ("update_group_urgency exists in database", ["python", "-c",
        "from database import update_group_urgency; print('update_group_urgency OK')"]),
]

failures = []
for name, cmd in checks:
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI")
    combined = result.stdout.strip() + result.stderr.strip()
    if result.returncode != 0 or ('Error' in combined and 'OK' not in combined):
        print(f"FAIL [{name}]: {combined[:300]}")
        failures.append(name)
    else:
        print(f"PASS [{name}]: {combined[:200]}")

if failures:
    print(f"\n{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
else:
    print("\nAll checks PASSED.")
