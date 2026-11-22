"""
ml/urgency_prediction.py
------------------------
Rule-based urgency scoring for CivicSignal AI.

NOTE: This is explicitly a rule-based system, NOT an ML model.
The scoring is transparent and deterministic.

No imports from database.py or pages/.
"""


def predict_urgency(text: str, group_report_count: int = 1) -> tuple:
    """
    Predict complaint urgency using a rule-based keyword scoring system.

    Scoring rules
    -------------
    - Emergency keyword match  : +3 points (capped at first match)
    - Safety keyword match     : +2 points (capped at first match)
    - group_report_count >= 10 : +2 points
    - group_report_count >= 5  : +1 point  (not stacked with >= 10)

    Thresholds
    ----------
    score >= 4  → "High"
    score >= 2  → "Medium"
    score <  2  → "Low"

    Parameters
    ----------
    text : str
        Complaint description (raw or pre-cleaned; lowercased internally).
    group_report_count : int
        Number of citizens already reporting the same issue group.

    Returns
    -------
    tuple[str, int]
        (urgency_level, score)  e.g. ("High", 5)
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ''

    text_lower = text.lower()
    score = 0

    emergency_keywords = [
        'fire', 'flood', 'accident', 'collapse', 'electrocution',
        'gas leak', 'sewage overflow', 'explosion', 'drowning',
        'structural damage', 'emergency', 'critical', 'fatal',
        'death', 'injury', 'dead', 'burst', 'leak'
    ]

    safety_keywords = [
        'dangerous', 'hazard', 'risk', 'broken', 'blocked',
        'unsafe', 'leaking', 'overflowing', 'damaged', 'fallen',
        'exposed wire', 'sparking', 'electrocution', 'overflow',
        'cracked', 'pothole', 'stagnant', 'foul smell'
    ]

    # Emergency keywords — take first hit only (+3)
    for kw in emergency_keywords:
        if kw in text_lower:
            score += 3
            break

    # Safety keywords — take first hit only (+2)
    for kw in safety_keywords:
        if kw in text_lower:
            score += 2
            break

    # Volume-based scoring (not stacked)
    if group_report_count >= 10:
        score += 2
    elif group_report_count >= 5:
        score += 1

    if score >= 4:
        return 'High', score
    elif score >= 2:
        return 'Medium', score
    return 'Low', score


if __name__ == '__main__':
    print(predict_urgency('dangerous flood emergency in residential area', 12))
    print(predict_urgency('minor crack on the pavement', 1))
    print(predict_urgency('water pipe leaking heavily on the street', 6))
