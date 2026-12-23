"""
QRR 主迭代控制模块。

目标：
1. 串联 Questioner -> Reflector -> Recorder 循环。
2. 命中相似模板时直接复用；未命中时从基础提示词开始推理。
3. 通过后仅在“新题型/新模板”场景下写入知识库，并补充知识图谱元数据。

说明：
- 主循环统一使用 QRRMainLoop 命名。
- Retrieve 为 Questioner 内部子能力（检索与重排），不作为独立模块暴露。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from knowledge_graph import KnowledgeGraphBuilder
from optimizer import PromptOptimizer
from questioner import Questioner
from recorder import Recorder, RecorderResult
from reflector import Reflector


@dataclass
class MainLoopConfig:
    """主循环配置。"""

    max_turns: int = 3
    retrieval_top_k: int = 1
    retrieval_threshold: float = 0.82
    save_similarity_threshold: float = 0.92
    enable_questioner_retrieval: bool = True
    enable_retrieval: Optional[bool] = None
    enable_memory_save: bool = True
    enable_graph_build: bool = True

    def __post_init__(self) -> None:
        # 向后兼容：旧参数 enable_retrieval 仍可用，并映射到新命名。
        if self.enable_retrieval is not None:
            self.enable_questioner_retrieval = bool(self.enable_retrieval)


def _extract_core_question(text: str) -> str:
    """提取核心题干，去除额外说明与选项噪音。"""
    match = re.search(r"题目：(.*?)(?=\n选项：|\Z)", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()[:300]


def _tokenize_pattern(text: str) -> set[str]:
    """将抽象题型文本切成轻量 token，用于检索后重排。"""
    normalized = str(text or "").strip().lower()
    if not normalized:
        return set()

    english_tokens = re.findall(r"[a-z][a-z0-9_]{1,}", normalized)
    chinese_runs = re.findall(r"[\u4e00-\u9fff]{2,}", normalized)

    tokens = set(english_tokens)
    for run in chinese_runs:
        if len(run) <= 2:
            tokens.add(run)
            continue
        for index in range(len(run) - 1):
            tokens.add(run[index : index + 2])
    return tokens


@dataclass
class AskContext:
    domain: str
    core_question: str
    abstracted_content: str
    question_intent: str
    search_query: str
    current_prompt: Optional[str]
    retrieved_template: Optional[str]
    retrieved_similarity: Optional[float]
    retrieval_source_id: Optional[str]
    retrieval_source_question: Optional[str]
    retrieval_hit: bool


@dataclass
class ReflectResult:
    is_pass: bool
    final_prompt: str
    turn_record: Dict[str, Any]


@dataclass
class QRRResult(Mapping[str, Any]):
    """QRR 主循环统一结果对象。

    设计目标：
    - 对内提供稳定字段，便于后续类型化扩展；
    - 对外保持与历史 dict 结果兼容，避免前端和脚本同时大改。
    """

    workflow: str
    final_answer: str
    final_prompt: str
    is_pass: bool
    domain: str
    total_turns: int
    history: List[Dict[str, Any]]
    retrieved_template: Optional[str]
    retrieved_similarity: Optional[float]
    retrieval_source_id: Optional[str]
    retrieval_source_question: Optional[str]
    abstracted_content: str
    question_intent: str
    question_template: Optional[str]
    memory_saved: bool
    prompt_reason: str
    knowledge_graph: Optional[Dict[str, Any]]
    search_query: str
    retrieval_hit: bool
    save_skipped_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow": self.workflow,
            "final_answer": self.final_answer,
            "final_prompt": self.final_prompt,
            "is_pass": self.is_pass,
            "domain": self.domain,
            "total_turns": self.total_turns,
            "history": self.history,
            "retrieved_template": self.retrieved_template,
            "retrieved_similarity": self.retrieved_similarity,
            "retrieval_source_id": self.retrieval_source_id,
            "retrieval_source_question": self.retrieval_source_question,
            "abstracted_content": self.abstracted_content,
            "question_intent": self.question_intent,
            "question_template": self.question_template,
            "memory_saved": self.memory_saved,
            "prompt_reason": self.prompt_reason,
            "knowledge_graph": self.knowledge_graph,
            "search_query": self.search_query,
            "retrieval_hit": self.retrieval_hit,
            "save_skipped_reason": self.save_skipped_reason,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def items(self):
        return self.to_dict().items()

    def keys(self):
        return self.to_dict().keys()

    def values(self):
        return self.to_dict().values()


class QuestionerModule:
    """问模块：封装问题抽象、检索重排（Retrieve）与答案生成。"""

    def __init__(self, config: MainLoopConfig, questioner: Questioner, memory_manager: Optional[Any]):
        self.config = config
        self.questioner = questioner
        self.memory_manager = memory_manager

    def prepare(
        self,
        question: str,
        question_type: str,
        initial_prompt: Optional[str] = None,
    ) -> AskContext:
        domain = self._infer_domain(question)
        core_question = _extract_core_question(question)
        abstracted_content = self._abstract_question_pattern(core_question)
        question_intent = self._infer_question_intent(core_question)
        search_query = self._build_search_query(domain, abstracted_content)

        current_prompt = initial_prompt
        retrieved_template: Optional[str] = None
        retrieved_similarity: Optional[float] = None
        retrieval_source_id: Optional[str] = None
        retrieval_source_question: Optional[str] = None
        retrieval_hit = False

        if self.config.enable_questioner_retrieval and self.memory_manager is not None:
            candidate = self._select_retrieval_candidate(
                question=question,
                search_query=search_query,
                question_type=question_type,
                abstracted_content=abstracted_content,
                question_intent=question_intent,
            )
            if candidate:
                metadata = candidate.get("metadata") or {}
                retrieved_template = metadata.get("optimized_template")
                retrieved_similarity = float(candidate.get("similarity", 0.0))
                retrieval_source_id = candidate.get("id")
                retrieval_source_question = metadata.get("raw_question") or metadata.get("original_question")
                if retrieved_template:
                    current_prompt = retrieved_template
                    retrieval_hit = True

        return AskContext(
            domain=domain,
            core_question=core_question,
            abstracted_content=abstracted_content,
            question_intent=question_intent,
            search_query=search_query,
            current_prompt=current_prompt,
            retrieved_template=retrieved_template,
            retrieved_similarity=retrieved_similarity,
            retrieval_source_id=retrieval_source_id,
            retrieval_source_question=retrieval_source_question,
            retrieval_hit=retrieval_hit,
        )

    def ask(
        self,
        question: str,
        current_prompt: Optional[str],
        extra_context: str,
        question_type: str,
    ) -> Dict[str, Any]:
        if hasattr(self.questioner, "generate"):
            return self.questioner.generate(
                question=question,
                system_prompt=current_prompt,
                extra_context=extra_context,
                question_type=question_type,
            )
        return self.questioner.ask(
            question=question,
            retrieved_template=current_prompt,
            extra_context=extra_context,
            question_type=question_type,
        )

    def _infer_domain(self, question: str) -> str:
        try:
            if hasattr(self.questioner, "abstract_domain"):
                return self.questioner.abstract_domain(question)
        except Exception:
            logging.getLogger("QuestionerModule").warning("domain inference failed", exc_info=True)
        return "一般问题"

    def _abstract_question_pattern(self, core_question: str) -> str:
        if not getattr(self.questioner, "llm", None):
            return core_question

        try:
            from format_utils import to_chatml

            abstract_prompt = (
                "你是一个题型抽象助手。\n"
                "请将下述具体题目抽象成一个可复用的逻辑范式。\n"
                "要求：\n"
                "1. 丢弃具体实体名称；\n"
                "2. 只保留题目结构、关系类型与求解目标；\n"
                "3. 输出长度不超过20个字；\n"
                "4. 直接输出抽象短语，不要解释。\n\n"
                f"题目：{core_question}\n"
                "抽象范式："
            )
            raw = str(self.questioner.llm.invoke(to_chatml(abstract_prompt))).strip()
            raw = re.sub(r"^(抽象范式：|抽象内容：|范式：)", "", raw).strip()
            if 0 < len(raw) <= 80:
                return raw
        except Exception:
                logging.getLogger("QuestionerModule").warning("pattern abstraction failed", exc_info=True)
        return core_question

    @staticmethod
    def _infer_question_intent(core_question: str) -> str:
        text = str(core_question or "").strip().lower()
        if not text:
            return "unknown"

        if "where" in text or "哪里" in core_question or "何处" in core_question:
            return "location"
        if "why" in text or "为什么" in core_question:
            return "reason"
        if "how" in text or "如何" in core_question or "怎么" in core_question:
            return "method"
        if "when" in text or "什么时候" in core_question or "何时" in core_question:
            return "time"
        if "who" in text or "谁" in core_question:
            return "agent"
        if "aim to" in text or "purpose" in text or "目的" in core_question or "用途" in core_question:
            return "purpose"
        if "whether" in text or "is it true" in text or "是否" in core_question or "能否" in core_question:
            return "judgement"
        if "what" in text or "什么" in core_question or "哪个" in core_question:
            return "attribute"
        return "unknown"

    def _select_retrieval_candidate(
        self,
        question: str,
        search_query: str,
        question_type: str,
        abstracted_content: str,
        question_intent: str,
    ) -> Optional[Dict[str, Any]]:
        if self.memory_manager is None:
            return None

        if hasattr(self.memory_manager, "retrieve_candidates"):
            candidates = self.memory_manager.retrieve_candidates(
                query=search_query,
                top_k=max(self.config.retrieval_top_k, 5),
            )
        elif hasattr(self.memory_manager, "search_similar"):
            candidates = self.memory_manager.search_similar(
                query=search_query,
                top_k=max(self.config.retrieval_top_k, 5),
            )
        elif hasattr(self.memory_manager, "find_similar_case"):
            candidate = self.memory_manager.find_similar_case(
                query=search_query,
                threshold=self.config.retrieval_threshold,
                top_k=max(self.config.retrieval_top_k, 5),
            )
            candidates = [candidate] if candidate is not None else []
        else:
            candidates = []
        if not candidates:
            return None

        best_item: Optional[Dict[str, Any]] = None
        best_score = -1.0
        for item in candidates:
            score = self._score_retrieval_candidate(
                item=item,
                question=question,
                question_type=question_type,
                abstracted_content=abstracted_content,
                question_intent=question_intent,
            )
            if score > best_score:
                best_score = score
                best_item = item

        if best_item is None or best_score < self.config.retrieval_threshold:
            return None
        return best_item

    def _score_retrieval_candidate(
        self,
        item: Dict[str, Any],
        question: str,
        question_type: str,
        abstracted_content: str,
        question_intent: str,
    ) -> float:
        metadata = item.get("metadata") or {}
        base_similarity = float(item.get("similarity", 0.0))
        score = base_similarity
        current_question = str(question or "").strip()
        candidate_question = str(metadata.get("raw_question") or metadata.get("original_question") or "").strip()

        if current_question and candidate_question and candidate_question == current_question:
            score += 0.15

        candidate_status = str(metadata.get("case_status", "")).strip().lower()
        if not candidate_status:
            candidate_status = "passed" if bool(metadata.get("is_pass", True)) else "failed"
        if candidate_question != current_question:
            if candidate_status == "passed":
                score += 0.02
            elif candidate_status == "failed":
                score -= 0.06

        candidate_question_type = str(metadata.get("question_type", "")).strip()
        if candidate_question_type and question_type and candidate_question_type == question_type:
            score += 0.02

        candidate_intent = str(metadata.get("question_intent", "")).strip()
        if not candidate_intent:
            raw_question = metadata.get("raw_question") or metadata.get("original_question") or ""
            candidate_intent = self._infer_question_intent(_extract_core_question(str(raw_question)))

        if question_intent != "unknown" and candidate_intent != "unknown":
            if candidate_intent == question_intent:
                score += 0.04
            else:
                score -= 0.25

        candidate_pattern = str(metadata.get("abstract_pattern", "")).strip()
        overlap_score = self._pattern_overlap_score(abstracted_content, candidate_pattern)
        if overlap_score >= 0.6:
            score += 0.03
        elif 0.0 < overlap_score < 0.2:
            score -= 0.05

        return score

    @staticmethod
    def _pattern_overlap_score(current_pattern: str, candidate_pattern: str) -> float:
        current_tokens = _tokenize_pattern(current_pattern)
        candidate_tokens = _tokenize_pattern(candidate_pattern)
        if not current_tokens or not candidate_tokens:
            return 0.0
        union = current_tokens | candidate_tokens
        if not union:
            return 0.0
        return len(current_tokens & candidate_tokens) / len(union)

    @staticmethod
    def _build_search_query(domain: str, abstracted_content: str) -> str:
        return f"领域：{domain}\n抽象特征：{abstracted_content}"


class ReflectorModule:
    """思模块：封装反思判定与提示词优化。"""

    def __init__(self, reflector: Reflector):
        self.reflector = reflector

    def reflect(
        self,
        question: str,
        answer: str,
        question_type: str,
        ground_truth: Optional[str],
        retrieved_template: Optional[str],
        ask_result: Dict[str, Any],
    ) -> ReflectResult:
        if hasattr(self.reflector, "review"):
            review_result = self.reflector.review(
                question=question,
                answer=answer,
                question_type=question_type,
                ground_truth=ground_truth,
                retrieved_template=retrieved_template,
                current_prompt=ask_result["prompt_used"],
            )
            reflect_result = review_result["critique"]
        else:
            reflect_result = self.reflector.reflect(
                question=question,
                answer=answer,
                question_type=question_type,
                ground_truth=ground_truth,
                retrieved_template=retrieved_template,
                prompt_used=ask_result["prompt_used"],
            )
            review_result = {
                "is_pass": reflect_result["is_pass"],
                "critique": reflect_result,
                "next_prompt": ask_result["prompt_used"],
                "optimization": None,
            }

        turn_record: Dict[str, Any] = {
            "turn": 0,
            "prompt_before": ask_result.get("prompt_rendered", ask_result["prompt_used"]),
            "answer": answer,
            "critique": reflect_result,
        }

        if review_result["is_pass"]:
            final_prompt = review_result.get("next_prompt") or ask_result["prompt_used"]
            turn_record["prompt_after"] = final_prompt
            return ReflectResult(is_pass=True, final_prompt=final_prompt, turn_record=turn_record)

        optimize_result = review_result.get("optimization")
        final_prompt = review_result.get("next_prompt") or ask_result["prompt_used"]
        if optimize_result is not None:
            turn_record["optimization"] = optimize_result
        turn_record["prompt_after"] = final_prompt
        return ReflectResult(is_pass=False, final_prompt=final_prompt, turn_record=turn_record)

class MemoryModule(Recorder):
    """兼容别名：历史代码中的 MemoryModule。"""


class RecorderModule(Recorder):
    """三体命名实现：Recorder（记）。"""


class QRRMainLoop:
    """
    QRR 主循环控制器。

    说明：
    - 默认可共享一个 LLM 给 Questioner/Reflector，减少显存占用。
    - 若外部已构造好模块实例，可直接注入以便测试。
    - 三体协作视角：Questioner(问) -> Reflector(思) -> Recorder(记)。
    """

    def __init__(
        self,
        config: Optional[MainLoopConfig] = None,
        llm: Optional[Any] = None,
        questioner: Optional[Questioner] = None,
        reflector: Optional[Reflector] = None,
        optimizer: Optional[PromptOptimizer] = None,
        memory_manager: Optional[Any] = None,
        template_extractor: Optional[Any] = None,
        knowledge_graph_builder: Optional[KnowledgeGraphBuilder] = None,
    ):
        self.config = config or MainLoopConfig()
        self.memory_manager = memory_manager
        self.template_extractor = template_extractor
        self.knowledge_graph_builder = knowledge_graph_builder
        self.optimizer = optimizer

        if llm is None and not (questioner and reflector):
            from model_loader import build_langchain_llm

            llm = build_langchain_llm()

        self.questioner = questioner or Questioner(llm=llm)
        self.reflector = reflector or Reflector(llm=llm, optimizer=optimizer)
        if self.optimizer is None:
            self.optimizer = getattr(self.reflector, "optimizer", None)

        if self.memory_manager is None and self.config.enable_questioner_retrieval:
            try:
                from memory_manager import MemoryManager

                self.memory_manager = MemoryManager()
            except Exception:
                self.memory_manager = None

        if self.template_extractor is None and self.config.enable_memory_save:
            try:
                from template_extractor import TemplateExtractor

                self.template_extractor = TemplateExtractor()
            except Exception:
                self.template_extractor = None

        if self.knowledge_graph_builder is None and self.config.enable_graph_build:
            self.knowledge_graph_builder = KnowledgeGraphBuilder(
                llm=getattr(self.questioner, "llm", None)
            )

        self.questioner_module = QuestionerModule(
            config=self.config,
            questioner=self.questioner,
            memory_manager=self.memory_manager,
        )
        self.reflector_module = ReflectorModule(
            reflector=self.reflector,
        )
        self.recorder_module = RecorderModule(
            config=self.config,
            memory_manager=self.memory_manager,
            template_extractor=self.template_extractor,
            knowledge_graph_builder=self.knowledge_graph_builder,
        )
        self.memory_module = self.recorder_module

    def run(
        self,
        question: str,
        initial_prompt: Optional[str] = None,
        question_type: str = "通用",
        extra_context: str = "无",
        ground_truth: Optional[str] = None,
    ) -> QRRResult:
        """执行一次问 -> 思 -> 记协同工作流。"""
        if not question or not question.strip():
            raise ValueError("question 不能为空。")

        ask_context = self.questioner_module.prepare(
            question=question,
            question_type=question_type,
            initial_prompt=initial_prompt,
        )
        history: List[Dict[str, Any]] = []
        current_prompt = ask_context.current_prompt
        final_answer = ""
        final_pass = False
        final_prompt = initial_prompt or self.questioner.config.base_prompt
        template_text: Optional[str] = None
        knowledge_graph: Optional[Dict[str, Any]] = None
        memory_saved = False
        save_skipped_reason = ""
        prompt_reason = ""

        for turn_index in range(1, self.config.max_turns + 1):
            ask_result = self.questioner_module.ask(
                question=question,
                current_prompt=current_prompt,
                extra_context=extra_context,
                question_type=question_type,
            )
            final_answer = ask_result["answer"]

            reflect_result = self.reflector_module.reflect(
                question=question,
                answer=final_answer,
                question_type=question_type,
                ground_truth=ground_truth,
                retrieved_template=ask_context.retrieved_template,
                ask_result=ask_result,
            )

            turn_record = reflect_result.turn_record
            turn_record["turn"] = turn_index
            history.append(turn_record)
            final_prompt = reflect_result.final_prompt

            if reflect_result.is_pass:
                final_pass = True
                break

            current_prompt = reflect_result.final_prompt

        if not final_pass and len(history) > 1 and question_type in {"CommonsenseQA", "StrategyQA"}:
            final_answer = self._apply_majority_vote(final_answer, history, question_type)

        template_text = self.recorder_module.build_template_text(question)
        prompt_reason = self.recorder_module.build_prompt_reason(
            history,
            ask_context.retrieval_hit,
            final_pass,
        )
        if self.config.enable_memory_save:
            memory_result = self.recorder_module.remember(
                question=question,
                question_type=question_type,
                ask_context=ask_context,
                final_prompt=final_prompt,
                history=history,
                final_pass=final_pass,
                final_answer=final_answer,
            )
            memory_saved = memory_result.memory_saved
            save_skipped_reason = memory_result.save_skipped_reason
            knowledge_graph = memory_result.knowledge_graph
            prompt_reason = memory_result.prompt_reason
            template_text = memory_result.template_text

        return QRRResult(
            workflow="QRR",
            final_answer=final_answer,
            final_prompt=final_prompt,
            is_pass=final_pass,
            domain=ask_context.domain,
            total_turns=len(history),
            history=history,
            retrieved_template=ask_context.retrieved_template,
            retrieved_similarity=ask_context.retrieved_similarity,
            retrieval_source_id=ask_context.retrieval_source_id,
            retrieval_source_question=ask_context.retrieval_source_question,
            abstracted_content=ask_context.abstracted_content,
            question_intent=ask_context.question_intent,
            question_template=template_text,
            memory_saved=memory_saved,
            prompt_reason=prompt_reason,
            knowledge_graph=knowledge_graph,
            search_query=ask_context.search_query,
            retrieval_hit=ask_context.retrieval_hit,
            save_skipped_reason=save_skipped_reason,
        )

    def run_triad(
        self,
        question: str,
        initial_prompt: Optional[str] = None,
        question_type: str = "通用",
        extra_context: str = "无",
        ground_truth: Optional[str] = None,
    ) -> QRRResult:
        """三体风格别名接口：等价于 run。"""
        return self.run(
            question=question,
            initial_prompt=initial_prompt,
            question_type=question_type,
            extra_context=extra_context,
            ground_truth=ground_truth,
        )

    @staticmethod
    def _apply_majority_vote(
        final_answer: str,
        history: List[Dict[str, Any]],
        question_type: str,
    ) -> str:
        allowed_labels = ["A", "B", "C", "D", "E"] if question_type == "CommonsenseQA" else ["A", "B"]
        vote_counts: Dict[str, int] = {}
        for turn_record in history:
            label = Reflector._extract_mcq_final_label(turn_record["answer"], allowed_labels)
            if label:
                vote_counts[label] = vote_counts.get(label, 0) + 1

        if not vote_counts:
            return final_answer

        best_label = max(vote_counts.keys(), key=lambda key: vote_counts[key])
        final_label = Reflector._extract_mcq_final_label(final_answer, allowed_labels)
        if final_label == best_label:
            return final_answer

        for turn_record in reversed(history):
            if Reflector._extract_mcq_final_label(turn_record["answer"], allowed_labels) == best_label:
                return turn_record["answer"]
        return final_answer


def _run_minimal_unit_test() -> None:
    """最小单元测试：验证迭代优化路径。"""
    from langchain_core.language_models.fake import FakeListLLM

    q_llm = FakeListLLM(responses=["逻辑推理", "第一次回答（不完整）", "第二次回答（更完整）"])
    questioner = Questioner(llm=q_llm)

    r_llm = FakeListLLM(
        responses=[
            """
[FAIL]
问题列表：
- 缺少边界条件
提示词改进建议：
- 增加边界条件检查步骤
优化理由：
- 需要补足遗漏条件，避免结论跳步
""".strip(),
            "[PASS]",
        ]
    )
    reflector = Reflector(llm=r_llm)

    o_llm = FakeListLLM(responses=["你是严谨助手。请先给结论，再写步骤，并补充边界条件。"])
    optimizer = PromptOptimizer(llm=o_llm)

    loop = QRRMainLoop(
        config=MainLoopConfig(max_turns=3, enable_questioner_retrieval=False, enable_memory_save=False),
        questioner=questioner,
        reflector=reflector,
        optimizer=optimizer,
    )

    result = loop.run(question="如何判断一个数是否为质数？", question_type="逻辑推理")

    assert isinstance(result, QRRResult), "run 应返回 QRRResult 对象"
    assert result["workflow"] == "QRR", "工作流标记应为 QRR"
    assert result.workflow == "QRR", "对象字段访问异常"
    assert result["is_pass"] is True, "应在第二轮通过"
    assert result["total_turns"] == 2, "轮次应为 2"
    assert len(result["history"]) == 2, "history 长度应为 2"
    assert "optimization" in result["history"][0], "第一轮应包含优化记录"
    assert result.get("final_answer", "") == result.final_answer, "get 接口应与属性值一致"
    assert isinstance(result.to_dict(), dict) and result.to_dict()["workflow"] == "QRR", "to_dict 应可用"

    print("[main_loop] 最小单元测试通过。")
    print(result)


def _run_phase3_unit_test() -> None:
    """验证检索命中后会更新知识库中的最新提示词。"""

    class DummyMemoryManager:
        def __init__(self):
            self.saved_payload: Optional[Dict[str, Any]] = None

        def find_similar_case(
            self,
            query: str,
            threshold: float = 0.0,
            top_k: int = 1,
            exclude_case_id: Optional[str] = None,
        ) -> Optional[Dict[str, Any]]:
            _ = query, threshold, top_k, exclude_case_id
            return {
                "id": "existing-case",
                "similarity": 0.95,
                "metadata": {
                    "optimized_template": "你是严谨助手，请先列条件再回答。",
                    "original_question": "领域：数学\n抽象特征：判断数值性质",
                    "raw_question": "判断 13 是否为质数",
                },
            }

        def save_case(self, **kwargs: Any) -> str:
            self.saved_payload = kwargs
            return "dummy-case-id"

    from langchain_core.language_models.fake import FakeListLLM

    questioner = Questioner(llm=FakeListLLM(responses=["数学判断", "最终答案：满足条件。"]))
    reflector = Reflector(llm=FakeListLLM(responses=["[PASS]"]))
    optimizer = PromptOptimizer(llm=FakeListLLM(responses=["不会用到"]))
    memory = DummyMemoryManager()

    loop = QRRMainLoop(
        config=MainLoopConfig(max_turns=3, retrieval_threshold=0.8),
        questioner=questioner,
        reflector=reflector,
        optimizer=optimizer,
        memory_manager=memory,
    )

    result = loop.run(question="判断 13 是否为质数", question_type="逻辑推理")
    assert isinstance(result, QRRResult), "检索路径也应返回 QRRResult 对象"
    assert result["retrieved_template"] is not None, "应命中检索模板"
    assert result["memory_saved"] is True, "命中相似模板后应更新知识库"
    assert result["save_skipped_reason"] == "", "成功写库时不应标记跳过原因"
    assert memory.saved_payload is not None, "应发生写库"
    assert memory.saved_payload.get("case_id") == "existing-case", "应覆盖原有知识记录"

    print("[main_loop] Phase3 最小单元测试通过。")
    print(result)


if __name__ == "__main__":
    _run_minimal_unit_test()
    _run_phase3_unit_test()
