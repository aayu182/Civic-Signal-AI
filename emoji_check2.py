"""Check emoji byte consistency between _PAGES list and elif condition."""
import re

with open(r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\app.py", encoding='utf-8') as f:
    content = f.read()

# Find all occurrences of 'Submit Complaint' with any preceding char (the emoji)
# and report the hex of the char before 'Submit'
results = []
for m in re.finditer(r'(.)Submit Complaint', content):
    emoji_char = m.group(1)
    codepoint = ord(emoji_char)
    utf8_hex = emoji_char.encode('utf-8').hex()
    results.append(f"pos={m.start()}: char=U+{codepoint:04X} utf8={utf8_hex}")

with open(r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\emoji_result.txt", 'w', encoding='utf-8') as f:
    for r in results:
        f.write(r + '\n')
    f.write(f"Total occurrences: {len(results)}\n")
print("Done")
