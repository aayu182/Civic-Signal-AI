from ml.duplicate_detection import DuplicateDetector
import pandas as pd
d = DuplicateDetector()
existing = pd.DataFrame([{
    'complaint_id': 'CMP-00000001',
    'description': 'Big potholes on road causing damage to vehicles',
    'location': 'Downtown',
    'department': 'Road Maintenance',
    'group_id': 'GRP-000001',
    'created_at': '2024-01-01'
}])
results = d.find_duplicates('There are large pits on the street', 'Downtown', existing, 'Road Maintenance')
print('Matches found:', len(results))
if results:
    r = results[0]
    print(f'  complaint_id: {r["complaint_id"]}')
    print(f'  raw_similarity: {r["raw_similarity"]:.4f}')
    print(f'  penalised_similarity: {r["penalised_similarity"]:.4f}')
    print(f'  duplicate_status: {r["duplicate_status"]}')
    print(f'  location_match: {r["location_match"]}')
    print(f'  reason: {r["reason"]}')
print('PASS' if results else 'FAIL - no duplicate detected')
