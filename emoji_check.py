"""Check emoji byte consistency between _PAGES list and elif condition."""
import sys
sys.path.insert(0, r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI")

# Read app.py and find the two emoji usages
with open(r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\app.py", encoding='utf-8') as f:
    content = f.read()

# Find '📝 Submit Complaint' occurrences
import re
matches = [(m.start(), m.group()) for m in re.finditer(r'.Submit Complaint', content)]
for pos, text in matches:
    # Show surrounding context and hex bytes
    snippet = content[max(0,pos-5):pos+30]
    print(f"pos={pos}: {snippet!r}")
    emoji_char = text[0]
    print(f"  emoji char: {emoji_char!r}  codepoint: U+{ord(emoji_char):04X}  bytes: {emoji_char.encode('utf-8').hex()}")
    print()
