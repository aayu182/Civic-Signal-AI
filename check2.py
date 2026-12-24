from ml.duplicate_detection import DuplicateDetector
import pandas as pd, numpy as np
d = DuplicateDetector()
e1 = d.encode('Big potholes on road')
e2 = d.encode('There are large pits on the street')
score = d.cosine_similarity(e1, e2)
print(f'Pothole/pits similarity: {score:.4f}')
print('PASS' if score >= 0.70 else 'FAIL - below threshold')
