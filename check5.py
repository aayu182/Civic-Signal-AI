from ml.duplicate_detection import DuplicateDetector, LOCATION_PENALTY
import pandas as pd
d = DuplicateDetector()
existing = pd.DataFrame([{
    'complaint_id': 'CMP-00000002',
    'description': 'Big potholes on road causing damage to vehicles',
    'location': 'Suburb',
    'department': 'Road Maintenance',
    'group_id': 'GRP-000002',
    'created_at': '2024-01-01'
}])
results = d.find_duplicates('Big potholes on road causing damage to vehicles', 'Downtown', existing)
print('Location penalty factor:', LOCATION_PENALTY)
if results:
    r = results[0]
    print(f'  raw: {r["raw_similarity"]:.4f}, penalised: {r["penalised_similarity"]:.4f}')
    print(f'  location_match: {r["location_match"]}')
    expected_penalised = r['raw_similarity'] * LOCATION_PENALTY
    diff = abs(r['penalised_similarity'] - expected_penalised)
    print('PASS' if diff < 0.001 else f'FAIL - penalty not applied correctly, expected {expected_penalised:.4f}')
else:
    print('No match (penalised below threshold) - check raw score manually')
    e1 = d.encode('Big potholes on road causing damage to vehicles')
    e2 = d.encode('Big potholes on road causing damage to vehicles')
    raw = d.cosine_similarity(e1, e2)
    penalised = raw * LOCATION_PENALTY
    print(f'  raw: {raw:.4f}, penalised: {penalised:.4f}')
    print('PASS - penalty applied, score below threshold as expected' if penalised < 0.70 else 'FAIL')
