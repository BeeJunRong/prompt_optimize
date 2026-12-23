"""
反思者模块。

目标：
1. 在 Questioner 产出答案后，执行自动反思。
2. 解析模型输出，区分“通过（PASS）”与“改进建议（FAIL）”。
3. 聚焦语义覆盖、逻辑自洽、语义漂移与完整性，输出结构化结果。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from format_utils import to_chatml
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from optimizer import PromptOptimizer


@dataclass
class ReflectorConfig:
    """Reflector 配置。"""

    pass_token: str = "[PASS]"


class Reflector:
    """QRR 反思器。"""

    def __init__(
        self,
        llm: Optional[Any] = None,
        config: Optional[ReflectorConfig] = None,
        optimizer: Optional[PromptOptimizer] = None,
    ):
        self.config = config or ReflectorConfig()
        self.llm = llm if llm is not None else self._build_default_llm()
        # 将提示词优化能力内聚到 Reflector，外部只需要调用一个“思”模块接口。
        self.optimizer = optimizer if optimizer is not None else PromptOptimizer(llm=self.llm)

        self.prompt_template_without_gt = PromptTemplate.from_template(
            """
你是 QRR 系统中的 Reflector。请审查刚才的回答是否真正解决了问题。

【用户问题】
{question}

【当前回答】
{answer}

【当前使用的提示词】
{prompt_used}

【命中的历史模板】
{retrieved_template}

请从以下维度审查：
1. 语义覆盖：回答是否真正覆盖了题目的核心约束与要求？
2. 逻辑自洽：推理过程是否与结论一致，是否有跳步或自相矛盾？
3. 语义漂移：是否被无关模板或无关思路带偏？
4. 完整性：是否遗漏关键步骤、关键限定、输出协议或最终结论？

判定规则：
- 如果回答已经足够正确、没有实质性错误、没有明显漂移，直接输出 [PASS]。
- 只有当存在实质性错误或需要修改提示词策略时，才输出 FAIL 结构。

输出格式必须严格为以下两种之一：
1. 仅输出：[PASS]
2. 输出：
[FAIL]
问题列表：
- ...
提示词改进建议：
- ...
优化理由：
- ...
""".strip()
        )

        self.prompt_template_with_gt = PromptTemplate.from_template(
            """
你是 QRR 系统中的 Reflector。现在有参考答案，请以参考答案为准审查当前回答。

【用户问题】
{question}

【参考答案】
{ground_truth}

【当前回答】
{answer}

【当前使用的提示词】
{prompt_used}

【命中的历史模板】
{retrieved_template}

请从以下维度反思：
1. 语义覆盖是否指向参考答案；
2. 逻辑链是否能导向参考答案；
3. 是否存在被历史模板带偏的语义漂移；
4. 需要怎样修改提示词，才能下次更稳定地产生参考答案。

判定规则：
- 如果当前回答已经成功得到了参考答案，并且推理逻辑自洽、没有明显漂移，直接输出 [PASS]。
- 如果结论与参考答案不符，或者推理过程存在严重跳跃/牵强附会，才输出 FAIL 结构。

输出格式必须严格为以下两种之一：
1. 仅输出：[PASS]
2. 输出：
[FAIL]
问题列表：
- ...
提示词改进建议：
- ...
优化理由：
- ...
""".strip()
        )

    @staticmethod
    def _build_default_llm() -> Any:
        from model_loader import build_langchain_llm

        return build_langchain_llm()

    def reflect(
        self,
        question: str,
        answer: str,
        question_type: Optional[str] = None,
        ground_truth: Optional[str] = None,
        retrieved_template: Optional[str] = None,
        prompt_used: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("question 不能为空。")
        if not answer or not answer.strip():
            raise ValueError("answer 不能为空。")

        if question_type in {"CommonsenseQA", "StrategyQA"}:
            label_scope = "A/B/C/D/E" if question_type == "CommonsenseQA" else "A/B"
            allowed_labels = ["A", "B", "C", "D", "E"] if question_type == "CommonsenseQA" else ["A", "B"]
            final_label = self._extract_mcq_final_label(answer, allowed_labels)
            if not final_label:
                return {
                    "is_pass": False,
                    "raw_feedback": "[FAIL] 缺少可解析 FINAL_ANSWER。",
                    "issues": ["回答未给出合法的 FINAL_ANSWER 行"],
                    "prompt_suggestions": [
                        f"最后一行必须严格为 FINAL_ANSWER: <{label_scope}>，且只能包含一个字母"
                    ],
                    "prompt_reasons": ["当前答案无法被系统稳定解析，评测与记忆写入都会失效"],
                }
            if ground_truth and final_label == ground_truth:
                return {
                    "is_pass": True,
                    "raw_feedback": self.config.pass_token,
                    "issues": [],
                    "prompt_suggestions": [],
                    "prompt_reasons": [],
                }

        if ground_truth:
            chain = self.prompt_template_with_gt | (lambda x: to_chatml(x.to_string())) | self.llm | StrOutputParser()
            raw_feedback = chain.invoke(
                {
                    "question": question.strip(),
                    "ground_truth": ground_truth,
                    "answer": answer.strip(),
                    "prompt_used": (prompt_used or "基础提示词").strip(),
                    "retrieved_template": (retrieved_template or "无").strip(),
                }
            ).strip()
        else:
            chain = self.prompt_template_without_gt | (lambda x: to_chatml(x.to_string())) | self.llm | StrOutputParser()
            raw_feedback = chain.invoke(
                {
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "prompt_used": (prompt_used or "基础提示词").strip(),
                    "retrieved_template": (retrieved_template or "无").strip(),
                    "pass_token": self.config.pass_token,
                }
            ).strip()

        return self._parse_feedback(raw_feedback)

    def evaluate(
        self,
        *,
        question: str,
        answer: str,
        question_type: Optional[str] = None,
        ground_truth: Optional[str] = None,
        retrieved_template: Optional[str] = None,
        prompt_used: Optional[str] = None,
    ) -> Dict[str, Any]:
        """稳定统一接口：评估一次回答质量。"""
        return self.reflect(
            question=question,
            answer=answer,
            question_type=question_type,
            ground_truth=ground_truth,
            retrieved_template=retrieved_template,
            prompt_used=prompt_used,
        )

    def review(
        self,
        *,
        question: str,
        answer: str,
        question_type: Optional[str] = None,
        ground_truth: Optional[str] = None,
        retrieved_template: Optional[str] = None,
        current_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """统一三体接口：先反思，再在失败时直接给出下一轮提示词。"""
        critique = self.reflect(
            question=question,
            answer=answer,
            question_type=question_type,
            ground_truth=ground_truth,
            retrieved_template=retrieved_template,
            prompt_used=current_prompt,
        )

        prompt_before = (current_prompt or "基础提示词").strip()
        if critique.get("is_pass", False):
            return {
                "is_pass": True,
                "critique": critique,
                "next_prompt": prompt_before,
                "optimization": None,
            }

        optimize_result = self.optimizer.rewrite(
            current_prompt=prompt_before,
            critique=critique,
            question_type=question_type,
        )
        next_prompt = optimize_result.get("prompt_after") or prompt_before
        return {
            "is_pass": False,
            "critique": critique,
            "next_prompt": next_prompt,
            "optimization": optimize_result,
        }

    def _parse_feedback(self, raw_feedback: str) -> Dict[str, Any]:
        upper_text = (raw_feedback or "").upper()
        if "[FAIL" not in upper_text:
            first_meaningful_line = self._extract_first_meaningful_line(raw_feedback)
            if first_meaningful_line.upper() == self.config.pass_token.upper() or "[PASS" in upper_text:
                return {
                    "is_pass": True,
                    "raw_feedback": raw_feedback,
                    "issues": [],
                    "prompt_suggestions": [],
                    "prompt_reasons": [],
                }

        issues: List[str] = []
        suggestions: List[str] = []
        reasons: List[str] = []
        current_section: Optional[str] = None

        for line in raw_feedback.splitlines():
            text = line.strip()
            if not text:
                continue
            if "问题列表" in text:
                current_section = "issues"
                continue
            if "提示词改进建议" in text:
                current_section = "suggestions"
                continue
            if "优化理由" in text or "保存理由" in text:
                current_section = "reasons"
                continue

            if text.startswith(("-", "*")):
                content = text[1:].strip()
            elif len(text) > 2 and text[0].isdigit() and text[1] in {".", "、"}:
                content = text[2:].strip()
            else:
                content = text

            if current_section == "issues":
                issues.append(content)
            elif current_section == "suggestions":
                suggestions.append(content)
            elif current_section == "reasons":
                reasons.append(content)

        if not issues and not suggestions and not reasons:
            suggestions = [raw_feedback]
            reasons = ["Reflector 返回了未结构化反馈，需要人工清洗或改进输出格式。"]
        elif not reasons:
            reasons = suggestions[:1] or ["需要修正提示词以降低回答错误或漂移风险。"]

        return {
            "is_pass": False,
            "raw_feedback": raw_feedback,
            "issues": issues,
            "prompt_suggestions": suggestions,
            "prompt_reasons": reasons,
        }

    @staticmethod
    def _extract_mcq_final_label(answer: str, allowed_labels: List[str]) -> str:
        allowed = set(allowed_labels)
        raw = (answer or "").strip().upper()
        if raw in allowed:
            return raw

        for line in reversed(raw.splitlines()):
            text = line.strip().replace("：", ":")
            if not text:
                continue
            if "FINAL_ANSWER" in text or "最终答案" in text or text.startswith("答案"):
                tail = text.split(":", 1)[1] if ":" in text else text
                match = re.search(r"[<\(\[]?\s*([A-Z])\s*[>\)\]]?", tail)
                if match and match.group(1) in allowed:
                    return match.group(1)
        return ""

    @staticmethod
    def _extract_first_meaningful_line(text: str) -> str:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("```"):
                continue
            return stripped
        return ""


def _run_minimal_unit_test() -> None:
    from langchain_core.language_models.fake import FakeListLLM

    pass_llm = FakeListLLM(responses=["[PASS]"])
    reflector_pass = Reflector(llm=pass_llm)
    res_pass = reflector_pass.reflect("2+2等于几？", "2+2=4")
    assert res_pass["is_pass"] is True, "PASS 场景解析失败"

    fail_text = """
[FAIL]
问题列表：
- 缺少边界条件说明
提示词改进建议：
- 要求先列出已知条件与未知量
优化理由：
- 只有先列条件，后续推理才不容易跳步
""".strip()
    fail_llm = FakeListLLM(responses=[fail_text])
    reflector_fail = Reflector(llm=fail_llm)
    res_fail = reflector_fail.reflect("如何解这个方程？", "答案是x=2")

    assert res_fail["is_pass"] is False, "FAIL 场景解析失败"
    assert len(res_fail["issues"]) >= 1, "未提取到问题列表"
    assert len(res_fail["prompt_suggestions"]) >= 1, "未提取到改进建议"
    assert len(res_fail["prompt_reasons"]) >= 1, "未提取到优化理由"

    print("[reflector] 最小单元测试通过。")
    print("PASS 示例:", res_pass)
    print("FAIL 示例:", res_fail)


if __name__ == "__main__":
    _run_minimal_unit_test()
