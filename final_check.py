"""Final verification: import check + app.py syntax check."""
import sys, os
sys.path.insert(0, r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI")

LOG = r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\final_out.txt"

def log(msg):
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

log("=== Final verification ===")

# 1. Import check
try:
    import streamlit
    from pages.submit_complaint import show_page
    log("import OK")
except Exception as e:
    log(f"FAIL import: {e}")
    sys.exit(1)

# 2. app.py syntax check
try:
    import ast
    with open(r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\app.py", encoding='utf-8') as f:
        source = f.read()
    ast.parse(source)
    # Verify no DEBUG lines remain
    if 'DEBUG: routing' in source or 'DEBUG: import' in source:
        log("FAIL: diagnostic st.write() lines still present in app.py")
        sys.exit(1)
    log("app.py syntax OK, no debug lines")
except Exception as e:
    log(f"FAIL app.py syntax: {e}")
    sys.exit(1)

# 3. .streamlit/config.toml exists
import os
config_path = r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\.streamlit\config.toml"
if os.path.exists(config_path):
    with open(config_path, encoding='utf-8') as f:
        cfg = f.read()
    if 'showSidebarNavigation = false' in cfg:
        log("config.toml OK: showSidebarNavigation = false")
    else:
        log("FAIL: showSidebarNavigation not set in config.toml")
        sys.exit(1)
else:
    log("FAIL: .streamlit/config.toml not found")
    sys.exit(1)

# 4. Model files exist
for model in ['tfidf_vectorizer.pkl', 'department_model.pkl', 'dept_tfidf.pkl']:
    p = os.path.join(r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\models", model)
    if os.path.exists(p):
        log(f"model OK: {model}")
    else:
        log(f"FAIL: missing model: {model}")
        sys.exit(1)

log("ALL CHECKS PASSED")
