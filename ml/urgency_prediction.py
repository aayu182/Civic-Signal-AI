"""
ml/urgency_prediction.py
Rule-based urgency classification for CivicSignal AI.
Clearly documented as rule-based scoring, NOT a trained ML model.
4 levels: CRITICAL / HIGH / MEDIUM / LOW
"""

# ── Score thresholds ──────────────────────────────────────────────────────────
# >= 6 → CRITICAL, >= 4 → HIGH, >= 2 → MEDIUM, else LOW
SCORE_CRITICAL = 6
SCORE_HIGH = 4
SCORE_MEDIUM = 2

# ── Keyword tables ────────────────────────────────────────────────────────────
CRITICAL_KEYWORDS = [
    'electric wire', 'fallen wire', 'live wire', 'electrocution',
    'open manhole', 'sewage flood', 'gas leak', 'building collapse',
    'fire', 'immediate danger', 'bijli ka taar',
    'khula manhole', 'aag', 'gas rissav'
]  # +5 points each

HIGH_KEYWORDS = [
    'pothole accident', 'major leak', 'pipeline burst', 'no water supply',
    'dangerous', 'hazard', 'broken streetlight', 'bada gaddha',
    'paani band', 'major', 'severe', 'serious'
]  # +3 points each

SAFETY_LOCATION_KEYWORDS = [
    'school', 'hospital', 'market', 'highway', 'main road',
    'skool', 'aspatal', 'busy', 'children', 'bacha', 'bache'
]  # +2 points each (sensitive location)

MEDIUM_KEYWORDS = [
    'garbage', 'waste', 'blocked drain', 'no electricity', 'pothole',
    'leakage', 'broken', 'kachra', 'nali band', 'bijli nahi'
]  # +2 points each

# Bonus points by number of group reports
GROUP_REPORT_BOOST = {5: 1, 10: 2, 20: 3}


def _apply_boost(score: int, group_report_count: int) -> int:
    boost = 0
    for threshold in sorted(GROUP_REPORT_BOOST.keys(), reverse=True):
        if group_report_count >= threshold:
            boost = GROUP_REPORT_BOOST[threshold]
            break
    return score + boost


def predict_urgency(text: str, group_report_count: int = 1):
    """
    Rule-based urgency prediction.
    Returns (urgency_level: str, confidence_score: float, explanation: str)
      urgency_level: 'Critical' | 'High' | 'Medium' | 'Low'
      (title-cased so it matches DB filters, dashboard stats and CSS badges)
      confidence_score: float in [0, 1] = min(total_score / 8.0, 1.0)
      explanation: human-readable string listing triggered keywords and their points
    """
    if not text:
        return ('LOW', 0.0, 'No text provided.')

    lower = text.lower()
    score = 0
    triggered = []

    for kw in CRITICAL_KEYWORDS:
        if kw in lower:
            score += 5
            triggered.append(f'+5 (critical keyword: "{kw}")')

    for kw in HIGH_KEYWORDS:
        if kw in lower:
            score += 3
            triggered.append(f'+3 (high keyword: "{kw}")')

    for kw in SAFETY_LOCATION_KEYWORDS:
        if kw in lower:
            score += 2
            triggered.append(f'+2 (sensitive location: "{kw}")')

    for kw in MEDIUM_KEYWORDS:
        if kw in lower:
            score += 2
            triggered.append(f'+2 (medium keyword: "{kw}")')

    score = _apply_boost(score, group_report_count)
    if group_report_count >= 5:
        triggered.append(f'+boost (group reports: {group_report_count})')

    confidence = min(score / 8.0, 1.0)

    # Title-cased on purpose: database stats/filters, dashboard charts and badge
    # CSS classes all compare against 'Critical'/'High'/'Medium'/'Low'.
    if score >= SCORE_CRITICAL:
        level = 'Critical'
    elif score >= SCORE_HIGH:
        level = 'High'
    elif score >= SCORE_MEDIUM:
        level = 'Medium'
    else:
        level = 'Low'

    explanation = '; '.join(triggered) if triggered else 'No urgency indicators found.'
    return (level, confidence, explanation)


def batch_predict_urgency(texts: list, group_counts: list = None) -> list:
    """
    Returns list of {urgency, confidence, explanation} dicts.
    """
    if group_counts is None:
        group_counts = [1] * len(texts)
    results = []
    for text, count in zip(texts, group_counts):
        level, conf, expl = predict_urgency(text, count)
        results.append({'urgency': level, 'confidence': conf, 'explanation': expl})
    return results
