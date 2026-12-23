from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from format_utils import to_chatml


@dataclass
class KnowledgeGraphBuilderConfig:
    max_entities: int = 8
    max_relations: int = 8


class KnowledgeGraphBuilder:
    def __init__(
        self,
        llm: Optional[Any] = None,
        config: Optional[KnowledgeGraphBuilderConfig] = None,
    ):
        self.llm = llm
        self.config = config or KnowledgeGraphBuilderConfig()
        self.stopwords = {
            "a",
            "an",
            "and",
            "are",
            "at",
            "be",
            "can",
            "do",
            "does",
            "for",
            "from",
            "get",
            "have",
            "how",
            "in",
            "is",
            "it",
            "might",
            "of",
            "on",
            "or",
            "people",
            "should",
            "that",
            "the",
            "their",
            "there",
            "they",
            "this",
            "to",
            "typically",
            "was",
            "what",
            "when",
            "where",
            "which",
            "who",
            "why",
            "with",
            "would",
            "you",
        }

    def build_payload(
        self,
        question: str,
        domain: str,
        abstract_pattern: str,
        optimized_template: str,
        prompt_reason: str,
    ) -> Dict[str, Any]:
        extracted = self._extract_with_llm(question)
        entities = extracted.get("entities") or self._fallback_entities(question)
        relations = extracted.get("relations") or self._fallback_relations(question, entities)

        normalized_entities = self._normalize_entities(entities)
        normalized_relations = self._normalize_relations(relations, normalized_entities)
        triples = self._compose_triples(
            question=question,
            domain=domain,
            abstract_pattern=abstract_pattern,
            optimized_template=optimized_template,
            prompt_reason=prompt_reason,
            entities=normalized_entities,
            relations=normalized_relations,
        )
        graph_struct = self._compose_graph_struct(
            question=question,
            domain=domain,
            abstract_pattern=abstract_pattern,
            optimized_template=optimized_template,
            prompt_reason=prompt_reason,
            entities=normalized_entities,
            relations=normalized_relations,
        )

        return {
            "entities": normalized_entities,
            "relations": normalized_relations,
            "nodes": graph_struct["nodes"],
            "edges": graph_struct["edges"],
            "triples": triples,
        }

    def _extract_with_llm(self, question: str) -> Dict[str, Any]:
        if self.llm is None:
            return {}

        prompt = (
            "你是知识图谱抽取助手。请从问题中抽取实体和关系，并严格输出 JSON。\n"
            "输出格式："
            '{"entities": ["实体1"], "relations": [{"source": "实体1", "relation": "关系", "target": "实体2"}]}'
            "。\n"
            "要求：\n"
            "1. entities 只保留问题中真正关键的对象、地点、行为或概念；\n"
            "2. relations 只保留问题中显式或高置信隐含的关系；\n"
            "3. 不要输出解释，不要输出 Markdown。\n\n"
            f"问题：{question}"
        )
        try:
            raw = str(self.llm.invoke(to_chatml(prompt))).strip()
            data = json.loads(self._extract_json(raw))
            if isinstance(data, dict):
                return data
        except Exception:
            return {}
        return {}

    @staticmethod
    def _extract_json(text: str) -> str:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start : end + 1]
        return text

    def _fallback_entities(self, question: str) -> List[str]:
        english_tokens = re.findall(r"[A-Za-z][A-Za-z'_-]{2,}", question)
        chinese_tokens = re.findall(r"[\u4e00-\u9fa5]{2,6}", question)

        merged: List[str] = []
        for token in english_tokens + chinese_tokens:
            normalized = token.strip(" ?.,!;:'\"()[]{}").lower()
            if not normalized or normalized in self.stopwords:
                continue
            if normalized not in {item.lower() for item in merged}:
                merged.append(token.strip())
            if len(merged) >= self.config.max_entities:
                break
        return merged

    def _fallback_relations(self, question: str, entities: List[str]) -> List[Dict[str, str]]:
        relation_name = self._infer_question_relation(question)
        if len(entities) >= 2:
            return [
                {
                    "source": entities[0],
                    "relation": relation_name,
                    "target": entities[1],
                }
            ]
        if len(entities) == 1:
            return [
                {
                    "source": "问题",
                    "relation": relation_name,
                    "target": entities[0],
                }
            ]
        return []

    @staticmethod
    def _infer_question_relation(question: str) -> str:
        low = question.lower()
        if "where" in low or "哪里" in question or "何处" in question:
            return "asks_location_of"
        if "why" in low or "为什么" in question:
            return "asks_reason_for"
        if "how" in low or "如何" in question or "怎么" in question:
            return "asks_method_for"
        if "when" in low or "何时" in question or "什么时候" in question:
            return "asks_time_of"
        if "who" in low or "谁" in question:
            return "asks_agent_of"
        if "which" in low or "what" in low or "哪个" in question or "什么" in question:
            return "asks_attribute_of"
        return "relates_to"

    def _normalize_entities(self, entities: List[Any]) -> List[str]:
        output: List[str] = []
        for entity in entities[: self.config.max_entities]:
            text = str(entity or "").strip()
            if not text:
                continue
            if text.lower() not in {item.lower() for item in output}:
                output.append(text)
        return output

    def _normalize_relations(
        self,
        relations: List[Any],
        entities: List[str],
    ) -> List[Dict[str, str]]:
        output: List[Dict[str, str]] = []
        valid_lower = {entity.lower() for entity in entities}
        for item in relations[: self.config.max_relations]:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "")).strip()
            relation = str(item.get("relation", "")).strip() or "relates_to"
            target = str(item.get("target", "")).strip()
            if not source or not target:
                continue
            if valid_lower and source.lower() not in valid_lower and source != "问题":
                continue
            if valid_lower and target.lower() not in valid_lower:
                continue
            output.append(
                {
                    "source": source,
                    "relation": relation,
                    "target": target,
                }
            )
        return output

    @staticmethod
    def _compose_triples(
        question: str,
        domain: str,
        abstract_pattern: str,
        optimized_template: str,
        prompt_reason: str,
        entities: List[str],
        relations: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        question_node = question.strip()[:120]
        abstract_node = abstract_pattern.strip()[:120] or domain.strip() or "未抽象题型"
        template_node = optimized_template.strip()[:160] or "基础提示词"
        reason_node = prompt_reason.strip()[:160] or "首轮通过，无需额外优化"

        triples: List[Dict[str, str]] = [
            {"head": question_node, "relation": "belongs_to", "tail": domain.strip() or "通用"},
            {"head": question_node, "relation": "abstracted_as", "tail": abstract_node},
            {"head": abstract_node, "relation": "uses_template", "tail": template_node},
            {"head": template_node, "relation": "optimized_for", "tail": reason_node},
        ]
        for entity in entities:
            triples.append({"head": question_node, "relation": "mentions", "tail": entity})
        for relation in relations:
            triples.append(
                {
                    "head": relation["source"],
                    "relation": relation["relation"],
                    "tail": relation["target"],
                }
            )
        return triples

    @staticmethod
    def _compose_graph_struct(
        question: str,
        domain: str,
        abstract_pattern: str,
        optimized_template: str,
        prompt_reason: str,
        entities: List[str],
        relations: List[Dict[str, str]],
    ) -> Dict[str, List[Dict[str, str]]]:
        question_label = question.strip()[:120] or "未命名问题"
        domain_label = domain.strip() or "通用"
        pattern_label = abstract_pattern.strip()[:120] or domain_label
        template_label = optimized_template.strip()[:160] or "基础提示词"
        reason_label = prompt_reason.strip()[:160] or "首轮通过，无需额外优化"

        nodes: List[Dict[str, str]] = []
        edges: List[Dict[str, str]] = []
        seen_nodes: set[str] = set()
        seen_edges: set[tuple[str, str, str]] = set()

        def add_node(node_id: str, node_type: str, label: str) -> None:
            if node_id in seen_nodes:
                return
            seen_nodes.add(node_id)
            nodes.append(
                {
                    "id": node_id,
                    "type": node_type,
                    "label": label,
                }
            )

        def add_edge(source: str, target: str, edge_type: str) -> None:
            edge_key = (source, target, edge_type)
            if edge_key in seen_edges:
                return
            seen_edges.add(edge_key)
            edges.append(
                {
                    "source": source,
                    "target": target,
                    "type": edge_type,
                }
            )

        def slugify(prefix: str, label: str) -> str:
            normalized = re.sub(r"\s+", " ", label.strip().lower())
            normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", normalized).strip("_")
            return f"{prefix}:{normalized[:48] or 'node'}"

        question_id = slugify("question", question_label)
        domain_id = slugify("domain", domain_label)
        pattern_id = slugify("pattern", pattern_label)
        template_id = slugify("template", template_label)
        reason_id = slugify("reason", reason_label)

        add_node(question_id, "question", question_label)
        add_node(domain_id, "domain", domain_label)
        add_node(pattern_id, "pattern", pattern_label)
        add_node(template_id, "template", template_label)
        add_node(reason_id, "reason", reason_label)

        add_edge(question_id, domain_id, "belongs_to")
        add_edge(question_id, pattern_id, "abstracted_as")
        add_edge(pattern_id, template_id, "uses_template")
        add_edge(template_id, reason_id, "optimized_for")

        entity_id_map: Dict[str, str] = {}
        for entity in entities:
            entity_id = slugify("entity", entity)
            entity_id_map[entity] = entity_id
            add_node(entity_id, "entity", entity)
            add_edge(question_id, entity_id, "mentions")

        for relation in relations:
            source_label = relation["source"]
            target_label = relation["target"]
            source_id = question_id if source_label == "问题" else entity_id_map.get(source_label)
            target_id = entity_id_map.get(target_label)
            if not source_id or not target_id:
                continue
            add_edge(source_id, target_id, relation["relation"])

        return {
            "nodes": nodes,
            "edges": edges,
        }