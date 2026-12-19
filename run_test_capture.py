"""
run_test_capture.py
Runs the test suite and writes all output to a timestamped file.
"""
import subprocess, sys, os, time

ts = str(int(time.time()))
out_path = rf"C:\Users\HP\testresult_{ts}.txt"

r = subprocess.run(
    [sys.executable, "test_duplicate_detection.py"],
    cwd=r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI",
    capture_output=True, text=True, timeout=300
)

with open(out_path, "w", encoding="utf-8") as f:
    f.write("STDOUT:\n" + (r.stdout or "(empty)") + "\n")
    f.write("STDERR:\n" + (r.stderr or "(empty)") + "\n")
    f.write(f"RC={r.returncode}\n")
    f.write(f"FILE={out_path}\n")

print(f"Written: {out_path}")
print(f"RC={r.returncode}")
