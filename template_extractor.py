"""
模板抽象模块（Phase 3 - T3.1）

目标：
1. 将具体问题抽象为可复用模板。
2. 用轻量规则（正则）替换高变化实体，降低模板碎片化。

说明：
- 当前版本采用“可解释、可控”的规则策略，便于快速上线。
- 后续可扩展为 LLM 辅助抽取（例如对实体进行语义归类后再替换）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class TemplateExtractorConfig:
    """模板抽取配置。"""

    collapse_spaces: bool = True


class TemplateExtractor:
    """
    模板抽象器。

    默认替换规则：
    - URL      -> {url}
    - 邮箱     -> {email}
    - 日期     -> {date}
    - 百分比   -> {percent}
    - 数值     -> {number}
    """

    def __init__(self, config: TemplateExtractorConfig | None = None):
        self.config = config or TemplateExtractorConfig()

        self.patterns = [
            (re.compile(r"https?://\S+", flags=re.IGNORECASE), "{url}"),
            (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "{email}"),
            (
                re.compile(
                    r"\b\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}(?:日)?\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b"
                ),
                "{date}",
            ),
            (re.compile(r"\d+(?:\.\d+)?[%％]"), "{percent}"),
            (re.compile(r"\d+(?:\.\d+)?"), "{number}"),
        ]

    def extract(self, question: str) -> str:
        """将输入问题抽象成通用模板文本。"""
        if not question or not question.strip():
            raise ValueError("question 不能为空。")

        template = question.strip()
        for pattern, placeholder in self.patterns:
            template = pattern.sub(placeholder, template)

        if self.config.collapse_spaces:
            template = re.sub(r"\s+", " ", template).strip()

        return template


def _run_minimal_unit_test() -> None:
    """最小单元测试。"""
    extractor = TemplateExtractor()
    question = "2026-02-12 小明在 https://abc.com 看到价格涨了12.5%，邮箱是 test@abc.com，买了3个苹果。"
    template = extractor.extract(question)

    assert "{date}" in template, "日期未被替换"
    assert "{url}" in template, "URL 未被替换"
    assert "{percent}" in template, "百分比未被替换"
    assert "{email}" in template, "邮箱未被替换"
    assert "{number}" in template, "数字未被替换"

    print("[template_extractor] 最小单元测试通过。")
    print(template)


if __name__ == "__main__":
    _run_minimal_unit_test()