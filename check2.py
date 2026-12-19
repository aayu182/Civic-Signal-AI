import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from database import init_db, get_all_embeddings, save_embedding, add_complaint
import numpy as np
init_db()
# Insert a test complaint row first so save_embedding can UPDATE it
try:
    add_complaint('TEST-001', 'Test User', 'Test Title', 'Test description for embedding',
                  'Downtown', 'Road Maintenance', 'Low', 'Pending', 'GRP-TEST', 0.0)
except Exception:
    pass  # already exists is fine
save_embedding('TEST-001', np.array([0.1, 0.2, 0.3], dtype='float32'))
e = get_all_embeddings()
assert 'TEST-001' in e, f"TEST-001 not in keys: {list(e.keys())}"
print(f"CHECK2_PASS: Embedding round-trip OK, keys: {list(e.keys())}")
