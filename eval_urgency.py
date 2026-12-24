import sys, os
os.chdir(r'c:\Users\HP\OneDrive\Desktop\CivicSignal AI')
sys.path.insert(0, '.')
import pandas as pd
from ml.urgency_prediction import predict_urgency

try:
    df = pd.read_csv('data/sample_complaints.csv')
except Exception as e:
    print(f'Cannot read CSV: {e}')
    sys.exit(0)

if 'urgency' not in df.columns:
    print('No urgency column in sample_complaints.csv — skipping evaluation.')
    sys.exit(0)

predicted = []
for _, row in df.iterrows():
    text = str(row.get('description', '') or '')
    level, conf, _ = predict_urgency(text, 1)
    predicted.append(level)

df['predicted_urgency'] = predicted
levels = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']
for level in levels:
    actual = (df['urgency'] == level).sum()
    pred = (df['predicted_urgency'] == level).sum()
    correct = ((df['urgency'] == level) & (df['predicted_urgency'] == level)).sum()
    print(f'{level}: actual={actual}, predicted={pred}, correct={correct}')

overall = (df['urgency'] == df['predicted_urgency']).mean()
print(f'Overall accuracy: {overall:.2%}')
