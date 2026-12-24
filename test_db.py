import sys, os
os.chdir(r'c:\Users\HP\OneDrive\Desktop\CivicSignal AI')
sys.path.insert(0, '.')
from database import init_db, get_stats
init_db()
stats = get_stats()
print('DB OK')
print(stats)
