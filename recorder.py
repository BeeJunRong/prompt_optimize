from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from knowledge_graph import KnowledgeGraphBuilder


@dataclass
class RecorderResult:
    memory_saved: bool
    save_skipped_reason: str
    knowledge_graph: Optional[Dict[str, Any]]
    prompt_reason: str
    template_text: Optional[str]


class Recorder:
    """Recorder（记）：统一封装知识库写入与知识图谱构建。"""

    def __init__(
        self,
        config: Any,
        memory_manager: Optional[Any],
        template_extractor: Optional[Any],
        knowledge_graph_builder: Optional[KnowledgeGraphBuilder],
    ):
        self.config = config
        self.memory_manager = memory_manager
        self.template_extractor = template_extractor
        self.knowledge_graph_builder = knowledge_graph_builder

    def build_template_text(self, question: str) -> Optional[str]:
        if self.template_extractor is not None:
            try:
                return self.template_extractor.extract(question)
            except Exception:
                return question
        return question

    def build_prompt_reason(self, history: List[Dict[str, Any]], retrieval_hit: bool, final_pass: bool) -> str:
        for item in reversed(history):
            critique = item.get("critique", {}) or {}
            reasons = critique.get("prompt_reasons") or []
            if reasons:
                return " ".join(str(reason).strip() for reason in reasons if str(reason).strip())
            optimization = item.get("optimization", {}) or {}
            suggestions = optimization.get("suggestions") or []
            if suggestions:
                return " ".join(str(suggestion).strip() for suggestion in suggestions if str(suggestion).strip())
        if retrieval_hit:
            return "命中历史相似模板，并基于当前结果保留最新提示词。"
        if final_pass:
            return "首轮通过，无需额外优化。"
        return "达到当前迭代上限，保留最新提示词供后续同题继续迭代。"

    def remember(
        self,
        question: str,
        question_type: str,
        ask_context: Any,
        final_prompt: str,
        history: List[Dict[str, Any]],
        final_pass: bool,
        final_answer: str,
    ) -> RecorderResult:
        template_text = self.build_template_text(question)
        prompt_reason = self.build_prompt_reason(history, bool(getattr(ask_context, "retrieval_hit", False)), final_pass)

        if self.memory_manager is None:
            return RecorderResult(
                memory_saved=False,
                save_skipped_reason="memory_unavailable",
                knowledge_graph=None,
                prompt_reason=prompt_reason,
                template_text=template_text,
            )

        target_case_id = getattr(ask_context, "retrieval_source_id", None)
        if target_case_id is None:
            search_query = str(getattr(ask_context, "search_query", ""))
            retrieval_top_k = int(getattr(self.config, "retrieval_top_k", 1))
            save_similarity_threshold = float(getattr(self.config, "save_similarity_threshold", 0.92))
            exclude_case_id = getattr(ask_context, "retrieval_source_id", None)

            if hasattr(self.memory_manager, "match_case"):
                similar_case = self.memory_manager.match_case(
                    query=search_query,
                    threshold=save_similarity_threshold,
                    top_k=max(1, retrieval_top_k),
                    exclude_case_id=exclude_case_id,
                )
            else:
                similar_case = self.memory_manager.find_similar_case(
                    query=search_query,
                    threshold=save_similarity_threshold,
                    top_k=max(1, retrieval_top_k),
                    exclude_case_id=exclude_case_id,
                )
            if similar_case is not None:
                target_case_id = similar_case.get("id")

        knowledge_graph = None
        if bool(getattr(self.config, "enable_graph_build", True)) and self.knowledge_graph_builder is not None:
            knowledge_graph = self.knowledge_graph_builder.build_payload(
                question=question,
                domain=str(getattr(ask_context, "domain", "通用")),
                abstract_pattern=str(getattr(ask_context, "abstracted_content", "")),
                optimized_template=final_prompt,
                prompt_reason=prompt_reason,
            )

        extra_metadata: Dict[str, Any] = {
            "domain": getattr(ask_context, "domain", "通用"),
            "abstract_pattern": getattr(ask_context, "abstracted_content", ""),
            "question_intent": getattr(ask_context, "question_intent", "unknown"),
            "prompt_description": prompt_reason,
            "case_status": "passed" if final_pass else "failed",
            "is_pass": final_pass,
            "last_answer": final_answer,
            "retrieval_hit": bool(getattr(ask_context, "retrieval_hit", False)),
            "raw_question": question,
        }
        if template_text is not None:
            extra_metadata["question_template"] = template_text

        retrieved_similarity = getattr(ask_context, "retrieved_similarity", None)
        if retrieved_similarity is not None:
            extra_metadata["retrieved_similarity"] = retrieved_similarity
        if knowledge_graph is not None:
            extra_metadata["knowledge_graph"] = knowledge_graph
            extra_metadata["knowledge_graph_triples"] = knowledge_graph.get("triples", [])

        search_query = str(getattr(ask_context, "search_query", question))
        if hasattr(self.memory_manager, "upsert_case"):
            self.memory_manager.upsert_case(
                original_question=search_query,
                optimized_template=final_prompt,
                question_type=question_type,
                evolution_turns=len(history),
                reasoning_chain=history,
                case_id=target_case_id,
                extra_metadata=extra_metadata,
            )
        else:
            self.memory_manager.save_case(
                original_question=search_query,
                optimized_template=final_prompt,
                question_type=question_type,
                evolution_turns=len(history),
                reasoning_chain=history,
                case_id=target_case_id,
                extra_metadata=extra_metadata,
            )

        return RecorderResult(
            memory_saved=True,
            save_skipped_reason="",
            knowledge_graph=knowledge_graph,
            prompt_reason=prompt_reason,
            template_text=template_text,
        )
