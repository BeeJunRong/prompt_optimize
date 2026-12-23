import os
import re

files = [
    "./app.py",
    "./run_local_tools.py",
    "./run_case_study.py",
    "./compare_baseline_vs_qrr.py",
    "./main_loop.py",
    "./docs/系统使用与架构说明.md",
    "./docs/工程文档/02_概要与详细设计文档.md",
    "./docs/工程文档/总工程文档.md",
    "./docs/工程文档/07_核心开发资产文档.md",
    "./docs/工程文档/00_总工程文档.md",
    "./docs/系统技术框架文档.md"
]

def replace_in_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Replacements
    # Case sensitive exact replacements
    new_content = content.replace('Questioner', 'Questioner')
    new_content = new_content.replace('questioner', 'questioner')
    new_content = new_content.replace('QUESTIONER', 'QUESTIONER')

    if new_content != content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"Updated: {filepath}")

for file in files:
    if os.path.exists(file):
        replace_in_file(file)

print("Done!")
