"""
ml/preprocessing.py
-------------------
Text cleaning and normalisation for CivicSignal AI.
Provides a single public function: clean_text(text) -> str

No imports from database.py or pages/ — this is the bottom of the dependency graph.
"""

import re
import string
import nltk

# ── Silently download required NLTK data on first import ──────────────────────
for _pkg, _kind in [('punkt', 'tokenizers'), ('punkt_tab', 'tokenizers'), ('stopwords', 'corpora')]:
    try:
        nltk.data.find(f'{_kind}/{_pkg}')
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words('english'))


def clean_text(text: str) -> str:
    """
    Clean and normalise a complaint text string.

    Steps:
      1. Lowercase
      2. Remove digits
      3. Remove punctuation
      4. Tokenise with NLTK word_tokenize
      5. Remove English stopwords and very short tokens (len <= 2)
      6. Return joined string

    Parameters
    ----------
    text : str
        Raw complaint text.

    Returns
    -------
    str
        Cleaned, normalised text suitable for TF-IDF vectorisation.
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ''

    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return ' '.join(tokens)


if __name__ == '__main__':
    sample = "The road near Main Street has potholes and cracks. Very dangerous!"
    print(f"Input : {sample}")
    print(f"Output: {clean_text(sample)}")
