from ml.duplicate_detection import DuplicateDetector
d = DuplicateDetector()
print('Model:', type(d.model).__name__)
print('Threshold:', d.SIMILARITY_THRESHOLD if hasattr(d, 'SIMILARITY_THRESHOLD') else 'N/A')
print('CHECK1: PASS')
