"""Check which NLTK packages are locally available without network access."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nltk

packages = [
    ('punkt', 'tokenizers'),
    ('punkt_tab', 'tokenizers'),
    ('stopwords', 'corpora'),
]

for pkg, kind in packages:
    try:
        path = nltk.data.find(f'{kind}/{pkg}')
        print(f"FOUND   {kind}/{pkg}: {path}")
    except LookupError:
        print(f"MISSING {kind}/{pkg}")

print("NLTK data path:", nltk.data.path)
