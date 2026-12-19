import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml.duplicate_detection import DuplicateDetector
d = DuplicateDetector()
print(f"CHECK1_PASS: Model loaded: {d.model is not None}")
