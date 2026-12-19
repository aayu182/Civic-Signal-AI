"""
run_and_capture.py — runs the test and writes results to a file.
"""
import subprocess
import sys
import os

out_path = r"C:\Users\HP\test_results.txt"

result = subprocess.run(
    [sys.executable, "test_duplicate_detection.py"],
    cwd=r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI",
    capture_output=True,
    text=True,
    timeout=300,
)

with open(out_path, "w", encoding="utf-8") as f:
    f.write("=== STDOUT ===\n")
    f.write(result.stdout or "(empty)\n")
    f.write("\n=== STDERR ===\n")
    f.write(result.stderr or "(empty)\n")
    f.write(f"\n=== RETURNCODE: {result.returncode} ===\n")

print(f"Done. Results written to {out_path}")
print(f"Return code: {result.returncode}")
