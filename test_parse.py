import re
answer = """结论：James 应该选择 "A, midwest" 这个选项来寻找购买农田的好地方。

<推理过程>

James 正在寻找购买农田的好地方，这表明他需要一个与农业和农田紧密相关的地区。"""

allowed = ["A", "B", "C", "D", "E"]
for line in reversed(answer.splitlines()):
    text = line.strip().replace("：", ":")
    if not text:
        continue
    if "FINAL_ANSWER" in text or "最终答案" in text or text.startswith("答案"):
        tail = text.split(":", 1)[1] if ":" in text else text
        match = re.search(r"[<\(\[]?\s*([A-Z])\s*[>\)\]]?", tail)
        print("MATCH1", line, match.group(1) if match else None)
    elif "结论" in text:
        tail = text.split(":", 1)[1] if ":" in text else text
        match = re.search(r"[<\(\[]?\s*([A-Z])\s*[>\)\]]?", tail)
        print("MATCH2", text, match.group(1) if match else None)
