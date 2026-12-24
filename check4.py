from ml.duplicate_detection import DuplicateDetector
import pandas as pd
d = DuplicateDetector()
result = d.find_duplicates('Some complaint', 'Downtown', pd.DataFrame())
print('Empty DF result:', result)
print('PASS' if result == [] else 'FAIL')
