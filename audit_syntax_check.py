import py_compile, sys, os
os.chdir(r'c:\Users\HP\OneDrive\Desktop\CivicSignal AI')
files = [
    'app.py', 'database.py',
    'ml/duplicate_detection.py', 'ml/urgency_prediction.py',
    'pages/submit_complaint.py', 'pages/all_complaints.py',
    'pages/issue_groups.py', 'pages/analytics.py'
]
for f in files:
    try:
        py_compile.compile(f, doraise=True)
        print(f'OK: {f}')
    except py_compile.PyCompileError as e:
        print(f'FAIL: {f}: {e}')
