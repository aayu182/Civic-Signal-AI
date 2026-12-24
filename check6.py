from ml.duplicate_detection import DuplicateDetector
import pandas as pd
d = DuplicateDetector()
existing = pd.DataFrame([{
    'complaint_id': 'CMP-00000003',
    'description': 'The streetlight is broken on main street',
    'location': 'Downtown',
    'department': 'Electricity Department',
    'group_id': 'GRP-000003',
    'created_at': '2024-01-01'
}])
results = d.find_duplicates('There is garbage dumped near the park', 'Downtown', existing)
print('Unrelated matches:', len(results))
print('PASS' if len(results) == 0 else f'FAIL - should not detect duplicate, got {results}')
