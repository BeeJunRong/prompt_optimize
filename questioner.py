"""
提问者模块（Phase 2 - T2.1）

目标：
1. 构建基础 PromptTemplate。
2. 基于 LangChain LCEL 串联可调用链路。
3. 提供统一 ask 接口，能够接收输入并输出结果。

说明：
- 该模块默认支持接入真实 Qwen LLM，也支持注入测试用假模型（FakeListLLM）。
- 后续 Reflector / Optimizer / main_loop 将直接复用该模块输出。
"""

from __future__ import annotations
from format_utils import to_chatml

from dataclasses import dataclass
import logging
import re
from typing import Any, Dict, Optional

from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


@dataclass
class QuestionerConfig:
    """
    Questioner 配置。

    字段说明：
    - base_prompt: 冷启动时使用的默认系统提示词。
    - default_question_type: 问题类型缺省值，便于后续记录与检索。
    """

    base_prompt: str = (
        "你是一个严谨的问题求解助手。"
        "请严格围绕用户问题作答，优先给出清晰步骤和最终结论；"
        "若信息不足，请明确列出缺失条件，不要臆造。"
    )
    default_question_type: str = "通用"


class Questioner:
    """
    Questioner（执行者）

    核心职责：
    - 组织提示词（基础提示词或召回模板）
    - 调用 LLM 完成初次回答
    - 返回标准结构，便于下游反思模块消费
    """

    def __init__(self, llm: Optional[Any] = None, config: Optional[QuestionerConfig] = None):
        self.config = config or QuestionerConfig()

        # 若未注入 llm，则默认加载项目内的 Qwen LangChain 适配器。
        # 为避免导入时触发重模型初始化，采用延迟导入。
        self.llm = llm if llm is not None else self._build_default_llm()

        # Prompt 模板字段说明：
        # - system_prompt: 当前使用的提示词模板（可来自 base_prompt 或 memory 检索）
        # - question: 用户问题
        # - extra_context: 可选补充上下文（如工具结果、外部知识片段）
        self.prompt_template = PromptTemplate.from_template(
            """
【System Prompt】
{system_prompt}

【补充上下文】
{extra_context}

【用户问题】
{question}

请输出高质量答案：
1) 先给出结论；
2) 再给出关键推理步骤；
3) 如存在前提假设，请显式标注。
""".strip()
        )

        # LCEL 链路：PromptTemplate -> LLM -> 字符串解析
        self.chain = self.prompt_template | (lambda x: to_chatml(x.to_string())) | self.llm | StrOutputParser()

    @staticmethod
    def _build_default_llm() -> Any:
        """
        构建默认 LLM。

        说明：
        - 从本项目 model_loader 中加载已封装的 LangChain LLM。
        - 若后续需要切换模型，仅需替换 model_loader 的实现。
        """
        from model_loader import build_langchain_llm

        return build_langchain_llm()

    @staticmethod
    def _is_sampling_numerical_error(exc: Exception) -> bool:
        """识别采样阶段的数值异常（inf/nan/负概率）。"""
        text = str(exc or "").lower()
        return (
            "probability tensor contains either" in text
            or "nan" in text
            or "inf" in text
            or "multinomial" in text
        )


    def abstract_domain(self, question: str) -> str:
        """使用 LLM 将具体问题抽象为领域（大类）。"""
        prompt = (
            "请概括以下问题所属的【核心抽象领域】或【任务类型】（例如：商业管理、日常物理、人际交流、数学计算、常识逻辑等）。\n"
            "⚠️ 严格要求：只输出一个词或一个短语（不超过6个字），不要输出任何解释或标点！\n\n"
            f"题目：{question}\n"
            "领域："
        )
        try:
            resp = str(self.llm.invoke(prompt)).strip()
            # 严格剔除多余前缀和符号，仅保留中英文作为领域标签
            import re
            resp = re.sub(r'^(?:所属)?领域[:：\s]*', '', resp)
            # 移除任何可能的换行符或非文字描述
            domain = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fa5]+', '', resp)
            return domain[:6] if domain else "未分类常识"
        except Exception:
            return "未分类常识"

    def ask( 
        self,
        question: str,
        retrieved_template: Optional[str] = None,
        extra_context: str = "无",
        question_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        执行一次问答。

        参数：
        - question: 用户问题文本。
        - retrieved_template: 召回模板（可选）。若提供则覆盖 base_prompt。
        - extra_context: 额外上下文（可选）。
        - question_type: 问题类型（可选）。

        返回：
        {
            "question": str,
            "question_type": str,
            "prompt_used": str,
            "answer": str
        }
        """
        if not question or not question.strip():
            raise ValueError("question 不能为空。")

        prompt_used = retrieved_template.strip() if retrieved_template else self.config.base_prompt
        q_type = question_type or self.config.default_question_type

        # 选择题软模板：强调对比选项与给出最终标签，不做正则强裁剪。
        if q_type in {"CommonsenseQA", "StrategyQA"}:
            label_scope = "A/B/C/D/E" if q_type == "CommonsenseQA" else "A/B"
            allowed_labels = [x for x in "ABCDE" if x in label_scope] if q_type == "CommonsenseQA" else ["A", "B"]
            mcq_prompt = (
                f"{prompt_used}\n\n"
                "你正在回答常识选择题。请结合日常常识推理。提示：1) 识别题目核心实体与选项间的直接关系（如用途、地点、因果等）；2) 排除荒谬或强行关联的选项；3) 优先选择最符合日常直觉的答案，避免过度发散。\n"
                "输出要求：\n"
                "1) 简要写出推理过程（1-2句即可，直指核心原因）；\n"
                f"2) 最后一行必须单独写：FINAL_ANSWER: <{label_scope}>；\n"
                "3) FINAL_ANSWER 只能有一个选项字母；\n"
                "4) 即使不确定，也要给出最可能的唯一选项。\n\n"
                f"题目与选项：\n{question.strip()}"
            )
            mcq_llm = self.llm.bind(
                temperature=0.0,
                top_p=1.0,
                repetition_penalty=1.0,
                do_sample=False,
            )
            answer = str(mcq_llm.invoke(to_chatml(mcq_prompt))).strip()
            answer = self._ensure_mcq_final_answer(
                answer=answer,
                allowed_labels=allowed_labels,
                question_payload=question.strip(),
            )
            return {
                "question": question.strip(),
                "question_type": q_type,
                "prompt_used": prompt_used,
                "prompt_rendered": mcq_prompt,
                "answer": answer,
            }

        # invoke 入参为模板变量字典。
        invoke_payload = {
            "system_prompt": prompt_used,
            "extra_context": extra_context if extra_context.strip() else "无",
            "question": question.strip(),
        }
        try:
            answer = self.chain.invoke(invoke_payload)
        except RuntimeError as exc:
            if not self._is_sampling_numerical_error(exc):
                raise

            logging.getLogger("Questioner").warning(
                "detected sampling numerical error; retrying with greedy decode",
                exc_info=True,
            )
            # 降级到贪心解码，避免 torch.multinomial 在异常概率分布上崩溃。
            safe_llm = self.llm.bind(
                temperature=0.0,
                top_p=1.0,
                repetition_penalty=1.0,
                do_sample=False,
            )
            safe_chain = (
                self.prompt_template
                | (lambda x: to_chatml(x.to_string()))
                | safe_llm
                | StrOutputParser()
            )
            answer = safe_chain.invoke(invoke_payload)

        return {
            "question": question.strip(),
            "question_type": q_type,
            "prompt_used": prompt_used,
            "answer": answer.strip(),
        }

    def generate(
        self,
        *,
        question: str,
        system_prompt: Optional[str] = None,
        extra_context: str = "无",
        question_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """稳定统一接口：生成一次回答。"""
        return self.ask(
            question=question,
            retrieved_template=system_prompt,
            extra_context=extra_context,
            question_type=question_type,
        )

    def _ensure_mcq_final_answer(self, answer: str, allowed_labels: list[str], question_payload: str) -> str:
        """若未输出可解析最终选项，则让模型做一次最小化自校正。"""
        if self._extract_label_from_answer(answer, allowed_labels):
            return answer

        scope = "/".join(allowed_labels)
        repair_prompt = (
            "你刚才的回答没有给出可解析的最终选项。\n"
            "请仅输出一行，格式严格为：FINAL_ANSWER: <X>\n"
            f"其中 X 必须是 {scope} 之一，且只能出现一个字母。\n\n"
            f"题目与选项：\n{question_payload}\n\n"
            f"你之前的回答：\n{answer}\n"
        )
        repair_llm = self.llm.bind(
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            do_sample=False,
        )
        repaired = str(repair_llm.invoke(to_chatml(repair_prompt))).strip()
        repaired_label = self._extract_label_from_answer(repaired, allowed_labels)
        if repaired_label:
            return f"FINAL_ANSWER: {repaired_label}"

        # 第二层兜底：仅让模型输出单个字母，降低格式漂移风险。
        force_choice_prompt = (
            "请只输出一个大写字母，表示你最终选择的选项。\n"
            f"可选字母：{'/'.join(allowed_labels)}\n"
            "禁止输出任何解释、标点或其他字符。\n\n"
            f"题目与选项：\n{question_payload}\n\n"
            f"上一版回答：\n{answer}\n"
        )
        for _ in range(2):
            forced = str(repair_llm.invoke(to_chatml(force_choice_prompt))).strip()
            forced_label = self._extract_label_from_answer(forced, allowed_labels)
            if forced_label:
                return f"FINAL_ANSWER: {forced_label}"

        return answer

    @staticmethod
    def _extract_label_from_answer(text: str, allowed_labels: list[str]) -> str:
        allowed = set(allowed_labels)
        raw = (text or "").strip().upper()
        if raw in allowed:
            return raw

        for line in reversed(raw.splitlines()):
            normalized = line.strip().replace("：", ":")
            if not normalized:
                continue
            if "FINAL_ANSWER" in normalized or "最终答案" in normalized or normalized.startswith("答案"):
                tail = normalized.split(":", 1)[1] if ":" in normalized else normalized
                m = re.search(r"[<\(\[]?\s*([A-Z])\s*[>\)\]]?", tail)
                if m and m.group(1) in allowed:
                    return m.group(1)

        tokens = [tok for tok in raw.replace("：", ":").replace(",", " ").split() if tok]
        for tok in tokens:
            if tok in allowed:
                return tok
        return ""


def _run_minimal_unit_test() -> None:
    """
    最小单元测试（无 GPU / 无真实大模型依赖）。

    测试点：
    1) Questioner 能接收输入并返回标准结构；
    2) retrieved_template 能覆盖 base_prompt；
    3) 输出 answer 为字符串。
    """
    from langchain_core.language_models.fake import FakeListLLM

    fake_llm = FakeListLLM(responses=["结论：2+2=4。步骤：基础加法运算。"])
    questioner = Questioner(llm=fake_llm)

    result = questioner.ask(
        question="2+2等于几？",
        retrieved_template="请先给出结论，再给过程。",
        extra_context="这是一个基础数学问题。",
        question_type="逻辑推理",
    )

    assert isinstance(result, dict), "返回值应为 dict"
    assert "answer" in result and isinstance(result["answer"], str), "answer 字段缺失或类型错误"
    assert result["prompt_used"] == "请先给出结论，再给过程。", "召回模板未正确覆盖 base_prompt"
    assert result["question_type"] == "逻辑推理", "question_type 未按入参写入"

    print("[questioner] 最小单元测试通过。")
    print(result)


if __name__ == "__main__":
    _run_minimal_unit_test()
