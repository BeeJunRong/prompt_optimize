import re
text = '结论:James 最适合选择“midwest”作为购买农田的好地方。'
match = re.search(r"\b([A-E])\b", text.upper())
print(match.group(1) if match else "None")
