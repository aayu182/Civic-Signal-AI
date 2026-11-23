import re

with open(r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\app.py", encoding='utf-8') as f:
    content = f.read()

results = []
for m in re.finditer(r'(.{3})Submit Complaint', content):
    prefix = m.group(1)
    codepoints = [f"U+{ord(c):04X}" for c in prefix]
    results.append(f"pos={m.start()}: prefix_codepoints={codepoints}")

# Also check: does '📝 Submit Complaint' in '📝 Submit Complaint' evaluate True?
test_str = '\U0001f4dd Submit Complaint'
result = ('\U0001f4dd Submit Complaint' in test_str)
results.append(f"substring test: {'📝 Submit Complaint' in '📝 Submit Complaint'} (should be True)")

# Check what page routing condition actually uses
# Find the elif line
for line in content.split('\n'):
    if 'Submit Complaint' in line and ('elif' in line or '_PAGES' in line or "'" in line):
        codepoints = [(c, f"U+{ord(c):04X}") for c in line[:30]]
        results.append(f"LINE: {line.strip()[:60]}")

with open(r"c:\Users\HP\OneDrive\Desktop\CivicSignal AI\emoji_result3.txt", 'w', encoding='utf-8') as f:
    for r in results:
        f.write(r + '\n')
print("Done")
