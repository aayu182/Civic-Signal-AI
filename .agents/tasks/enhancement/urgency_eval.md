# Urgency Model Evaluation Report

**Date:** Phase 4 — Intelligent Urgency Detection  
**Model:** Rule-based scoring (`ml/urgency_prediction.py`)  
**Evaluation script:** `eval_urgency.py`  
**Output captured to:** `urgency_eval_out.txt`

## Evaluation Output (actual, unmodified)

```
CRITICAL: actual=0, predicted=11, correct=0
HIGH: actual=0, predicted=15, correct=0
MEDIUM: actual=0, predicted=23, correct=0
LOW: actual=0, predicted=22, correct=0
Overall accuracy: 0.00%
```

## Interpretation

`data/sample_complaints.csv` contains an `urgency` column, but all rows have
empty/null values in that column (every "actual" count is 0). The model made
predictions across all four levels (71 total rows), but accuracy cannot be
computed meaningfully because there are no ground-truth labels in the file.

**This is a data gap, not a model defect.**

## Next steps to get real accuracy figures

1. Add ground-truth urgency labels (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) to
   the `urgency` column in `data/sample_complaints.csv`.
2. Re-run `python eval_urgency.py` — it will produce per-level and overall
   accuracy automatically.

## Model thresholds (rule-based, fully transparent)

| Score | Level    |
|-------|----------|
| ≥ 6   | CRITICAL |
| ≥ 4   | HIGH     |
| ≥ 2   | MEDIUM   |
| < 2   | LOW      |

Confidence = `min(score / 8.0, 1.0)`
