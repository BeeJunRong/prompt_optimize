"""
提示词优化模块（Phase 2 - T2.3）

目标：
1. 将 Reflector 的改进建议转化为新的 System Prompt。
2. 提供稳定的兜底逻辑：即使模型输出异常，也能生成可用新提示词。
3. 输出结构化结果，便于主循环记录版本演化。
"""

from __future__ import annotations
from format_utils import to_chatml

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


@dataclass
class OptimizerConfig:
    """Prompt Optimizer 配置。"""

    min_prompt_length: int = 30


class PromptOptimizer:
    """
    Prompt Optimizer

    核心职责：
    - 输入：当前提示词 + Reflector 建议
    - 输出：新提示词（尽量保持原意，增加约束）
    """

    def __init__(self, llm: Optional[Any] = None, config: Optional[OptimizerConfig] = None):
        self.config = config or OptimizerConfig()
        self.llm = llm if llm is not None else self._build_default_llm()

        self.prompt_template = PromptTemplate.from_template(
            """
你是一个具备强大分析和总结能力的 Prompt 优化大师。
你的任务是根据 Reflector 的反馈，对前一轮未能得出标准答案的 Prompt 进行重度优化。

【原始规则/前一轮 Prompt】
{current_prompt}

【Reflector 发现的问题】
{issues}

【Reflector 提供的具体改进建议】
{suggestions}

优化核心要求（必须绝对遵守）：
1. 强烈拒绝抽象化：反思（Reflector）中提出的“具体的解题步骤”、“特定常识”、“如何排除干扰项的法则”（比如对某个特定词汇的分析、对具体地点的要求等），必须【毫无保留且具体地】变成新 Prompt 中的思考步骤。
   - 错误做法：抽象概括（将“辨别是否是泛指词”改写为“分析每个选项的属性”）。
   - 正确做法：直接在步骤中写明“请分析选项是泛指环境还是具体地点，排查掉泛指项”。
2. 保持 CoT（思维链）：新 prompt 必须要求回答在给出最终结论前先输出 <推理过程> 标签，一步步执行 Reflector 提出的新做题策略。
3. 你的输出【只能并且只有】一段纯文本的全新 Prompt（作为下一次解答使用的 System 指令），不可包含任何多余的开头寒暄、复述或代码标记。
""".strip()
        )

        self.chain = self.prompt_template | (lambda x: to_chatml(x.to_string())) | self.llm | StrOutputParser()

    @staticmethod
    def _build_default_llm() -> Any:
        """构建默认 LLM（复用 model_loader）。"""
        from model_loader import build_langchain_llm

        return build_langchain_llm()

    def optimize(
        self,
        current_prompt: str,
        critique: Dict[str, Any],
        question_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        执行一次提示词优化。

        返回结构：
        {
          "prompt_before": str,
          "prompt_after": str,
          "issues": List[str],
          "suggestions": List[str],
          "used_fallback": bool
        }
        """
        if not current_prompt or not current_prompt.strip():
            raise ValueError("current_prompt 不能为空。")

        issues = critique.get("issues", []) or []
        suggestions = critique.get("prompt_suggestions", []) or []

        issue_text = "\n".join([f"- {item}" for item in issues]) if issues else "- 无"
        suggestion_text = "\n".join([f"- {item}" for item in suggestions]) if suggestions else "- 无"

        raw_new_prompt = self.chain.invoke(
            {
                "current_prompt": current_prompt.strip(),
                "issues": issue_text,
                "suggestions": suggestion_text,
            }
        ).strip()

        used_fallback = False
        new_prompt = self._sanitize_new_prompt(raw_new_prompt)

        # 兜底：若模型输出异常（空、过短），采用规则增强策略生成新 prompt。
        if len(new_prompt) < self.config.min_prompt_length:
            used_fallback = True
            new_prompt = self._fallback_rewrite(current_prompt.strip(), issues, suggestions, question_type)

        return {
            "prompt_before": current_prompt.strip(),
            "prompt_after": new_prompt,
            "issues": issues,
            "suggestions": suggestions,
            "used_fallback": used_fallback,
        }

    def rewrite(
        self,
        *,
        current_prompt: str,
        critique: Dict[str, Any],
        question_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """稳定统一接口：基于反思结果重写提示词。"""
        return self.optimize(
            current_prompt=current_prompt,
            critique=critique,
            question_type=question_type,
        )

    @staticmethod
    def _clean_guidance_lines(lines: List[str]) -> List[str]:
        """清洗反思建议，过滤无意义噪声行。"""
        cleaned: List[str] = []
        for item in lines:
            text = (item or "").strip()
            if not text:
                continue
            if text in {"[FAIL]", "问题列表：", "提示词改进建议："}:
                continue
            cleaned.append(text)
        return cleaned
    @staticmethod
    def _sanitize_new_prompt(raw_text: str) -> str:
        """
        清理模型输出，移除常见前缀噪声及用户问题回声。
        """
        text = raw_text.strip()
        for prefix in ["新的系统提示词：", "优化后提示词：", "系统提示词：", "新的系统提示词正文：", "【系统提示词】"]:
            if text.startswith(prefix):
                text = text[len(prefix) :].strip()

        # Remove trailing question formats if they leaked into the prompt
        if "【User Question】" in text:
            text = text.split("【User Question】")[0].strip()
        if "题目与选项：" in text:
            text = text.split("题目与选项：")[0].strip()
        if "题目：" in text and "选项：" in text:
            text = text.split("题目：")[0].strip()
            
        return text


    @staticmethod
    def _fallback_rewrite(
        current_prompt: str,
        issues: List[str],
        suggestions: List[str],
        question_type: Optional[str] = None,
    ) -> str:
        """
        规则兜底重写：在原提示词后追加“执行约束”，保证可用性。
        """
        cleaned_issues = PromptOptimizer._clean_guidance_lines(issues)
        cleaned_suggestions = PromptOptimizer._clean_guidance_lines(suggestions)
        merged_guidance = cleaned_issues + cleaned_suggestions

        prompt = current_prompt.strip()
        lines: List[str] = [prompt]

        if question_type in {"CommonsenseQA", "StrategyQA"}:
            label_scope = "A/B/C/D/E" if question_type == "CommonsenseQA" else "A/B"
            if "【执行约束】" not in prompt:
                lines.extend(
                    [
                        "",
                        "【执行约束】",
                        "选择题输出要求：",
                        "- 可先给1-2行简短分析",
                        f"- 最后一行必须是 FINAL_ANSWER: <{label_scope}>",
                        "- FINAL_ANSWER 只能出现一个选项字母",
                        "- 若不确定，也必须给出最可能的唯一选项",
                    ]
                )

            round_id = prompt.count("【回合纠偏#") + 1
            lines.extend(
                [
                    "",
                    f"【回合纠偏#{round_id}】",
                    "上轮回答未通过，请严格执行以下纠偏策略：",
                    "- 先在心里完成选择，再输出，不要边想边输出无关文本",
                    f"- 末行必须严格为 FINAL_ANSWER: <{label_scope}>，且只能出现一个字母",
                    "- 禁止输出多个候选项、禁止输出与选项无关的地点/短语",
                ]
            )
            if merged_guidance:
                lines.append("- 本轮重点修复：")
                for item in merged_guidance[:3]:
                    lines.append(f"  * {item}")
            lines.append("- 生成最终行前自检：唯一性、合法标签、与题意一致")
        else:
            lines.extend(["", "【执行约束】"])
            if cleaned_issues:
                lines.append("请重点避免以下问题：")
                lines.extend([f"- {item}" for item in cleaned_issues])

            if cleaned_suggestions:
                lines.append("请执行以下优化建议：")
                lines.extend([f"- {item}" for item in cleaned_suggestions])

            lines.append("输出时必须包含：结论、步骤、假设/边界条件。")
        return "\n".join(lines)


def _run_minimal_unit_test() -> None:
    """
    最小单元测试（不依赖真实大模型）。

    覆盖点：
    1) 正常优化路径；
    2) 输出结构完整；
    3) 新提示词非空。
    """
    from langchain_core.language_models.fake import FakeListLLM

    fake_llm = FakeListLLM(
        responses=[
            "你是一个严谨求解助手。回答前先列出条件，再给出结论与步骤，并标注假设与边界条件。"
        ]
    )

    optimizer = PromptOptimizer(llm=fake_llm)
    critique = {
        "issues": ["遗漏边界条件"],
        "prompt_suggestions": ["要求先列出已知条件", "增加输出结构约束"],
    }

    result = optimizer.optimize("你是一个求解助手。", critique)

    assert isinstance(result, dict), "返回值应为 dict"
    assert isinstance(result["prompt_after"], str) and len(result["prompt_after"]) > 0, "新提示词为空"
    assert result["prompt_before"] == "你是一个求解助手。", "原提示词记录错误"

    print("[optimizer] 最小单元测试通过。")
    print(result)


if __name__ == "__main__":
    _run_minimal_unit_test()