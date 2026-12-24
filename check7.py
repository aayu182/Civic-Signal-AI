from database import init_db, save_embedding, get_all_embeddings, update_duplicate_status, get_pending_review_complaints
import numpy as np
init_db()
test_id = 'TEST-VERIFY-001'
emb = np.random.rand(384).astype('float32')
save_embedding(test_id, emb)
all_embs = get_all_embeddings()
if test_id in all_embs:
    retrieved = all_embs[test_id]
    diff = np.max(np.abs(retrieved - emb))
    print(f'Embedding round-trip max diff: {diff:.8f}')
    print('PASS' if diff < 1e-5 else 'FAIL - embedding mismatch')
else:
    print('FAIL - embedding not found in DB')
update_duplicate_status(test_id, 'pending_review')
pending = get_pending_review_complaints()
print('Pending review count:', len(pending))
print('duplicate_status update PASS' if any(r[0]==test_id for r in pending) else 'FAIL - status not updated')
