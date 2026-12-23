"""
记忆管理模块。

职责：
1. 初始化本地持久化 ChromaDB 客户端。
2. 加载 Embedding 模型（默认 BAAI/bge-m3，本地推理）。
3. 提供统一的写入、检索与相似案例判断接口，供 QRR 主循环直接调用。

说明：
- 当前实现优先使用本地 Embedding（SentenceTransformer），满足离线可用与可控性。
- 向量库的 Collection Schema 与需求文档保持一致。
- QRR 模式下会补充 domain、abstract_pattern、prompt_description、knowledge_graph 等元数据。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import chromadb
import numpy as np
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# 某些环境下 chromadb + posthog 版本组合会在 telemetry 上报时打印噪声日志，
# 这里直接静音该 logger，不影响核心功能。
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)


def _resolve_default_embedding_model() -> str:
    """
    解析默认 embedding 模型路径（离线优先）。

    优先顺序：
    1) 用户工作区已有本地模型目录
    2) 回退到 BAAI/bge-m3（需要联网）
    """
    local_candidates = [
        "/usrhome/junrong/agent-sys/bge-base-zh-v1.5",
        "/usrhome/junrong/ATR_sys/bge-base-zh-v1.5",
        "/usrhome/junrong/bge-base-zh-v1.5",
    ]
    for candidate in local_candidates:
        if Path(candidate).exists():
            return candidate
    return "BAAI/bge-m3"


@dataclass
class MemoryManagerConfig:
    """
    记忆模块配置。

    字段说明：
    - persist_dir: ChromaDB 本地持久化目录。
    - collection_name: 集合名，默认 prompt_knowledge_base。
    - embedding_model_name: Embedding 模型名（支持本地路径或 HuggingFace 名称）。
    - embedding_device: embedding 计算设备（cuda/cpu/auto）。
    - normalize_embeddings: 是否对向量做 L2 归一化，便于余弦相似度检索。
    """

    persist_dir: str = "/usrhome/junrong/agent-sys/chroma_data"
    collection_name: str = "prompt_knowledge_base"
    embedding_model_name: str = _resolve_default_embedding_model()
    embedding_device: str = "auto"
    normalize_embeddings: bool = True
    force_offline_embedding: bool = True
    hash_embedding_dim: int = 384


class HashEmbeddingModel:
    """
    本地哈希向量模型（离线兜底）。

    特性：
    - 不依赖网络与外部模型文件。
    - 向量维度固定，保证 Chroma 可正常写入/检索。
    - 语义效果弱于真实 embedding，仅用于离线可用性兜底。
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(
        self,
        texts: List[str],
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        _ = show_progress_bar
        vectors = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for token in text.split():
                digest = hashlib.md5(token.encode("utf-8")).hexdigest()
                index = int(digest[:8], 16) % self.dim
                sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
                vec[index] += sign

            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            vectors.append(vec)

        array = np.vstack(vectors) if vectors else np.zeros((0, self.dim), dtype=np.float32)
        return array if convert_to_numpy else array.tolist()


class SentenceTransformerEmbeddingFunction:
    """
    ChromaDB 自定义 embedding_function 适配器。

    Chroma 在 add/query 时会调用该对象，将原始文本转成向量。
    这里统一封装为 list[list[float]]，与 Chroma 接口保持一致。
    """

    def __init__(self, model: Any, normalize_embeddings: bool = True):
        self.model = model
        self.normalize_embeddings = normalize_embeddings

    def __call__(self, input: List[str]) -> List[List[float]]:
        """将批量文本编码为向量。"""
        vectors = self.model.encode(
            input,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return vectors.tolist()


class MemoryManager:
    """
    QRR 系统记忆管理器。

    提供能力：
    - 向量库初始化（本地持久化）
    - 成功案例写入
    - 相似模板检索
    - 集合计数/重置
    """

    def __init__(self, config: Optional[MemoryManagerConfig] = None):
        self.config = config or MemoryManagerConfig()

        # 1) 准备持久化目录
        self.persist_path = Path(self.config.persist_dir)
        self.persist_path.mkdir(parents=True, exist_ok=True)

        # 2) 加载 embedding 模型
        self.embedding_model = self._load_embedding_model()
        self.embedding_fn = SentenceTransformerEmbeddingFunction(
            model=self.embedding_model,
            normalize_embeddings=self.config.normalize_embeddings,
        )

        # 3) 初始化 Chroma 客户端与集合
        self.client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self._init_collection()

    def _load_embedding_model(self) -> Any:
        """
        加载 Embedding 模型。

        设备策略：
        - auto: 若可用 CUDA 则走 cuda，否则走 cpu。
        - 也支持显式传入 cuda/cpu。
        """
        if self.config.embedding_device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        else:
            device = self.config.embedding_device

        model_name_or_path = self.config.embedding_model_name
        local_path = Path(model_name_or_path)
        is_local_model = local_path.exists()

        # 离线优先：默认禁止联网拉取，避免在无网络环境反复重试。
        if self.config.force_offline_embedding:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            model = SentenceTransformer(
                model_name_or_path,
                device=device,
                local_files_only=(self.config.force_offline_embedding or is_local_model),
            )
            model.max_seq_length = 512
            return model
        except Exception as exc:
            print(
                "[memory_manager] Embedding 模型加载失败，已回退到本地哈希向量模式。"
                f" model={model_name_or_path}, reason={exc}"
            )
            return HashEmbeddingModel(dim=self.config.hash_embedding_dim)

    def _init_collection(self) -> Collection:
        """
        初始化或获取集合。

        关键点：
        - 使用 cosine 距离，适合语义检索。
        - 指定 embedding_function，后续 add/query 可直接传 documents/query_texts。
        """
        return self.client.get_or_create_collection(
            name=self.config.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_fn,
        )

    def save_case(
        self,
        original_question: str,
        optimized_template: str,
        question_type: str,
        evolution_turns: int,
        reasoning_chain: Optional[List[Dict[str, Any]]] = None,
        case_id: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        保存或更新案例到向量库。

        入库策略：
        - documents 存原始问题（便于直接基于 query_texts 检索）。
        - metadata 存模板及演化信息（便于命中后直接复用）。
        - 若传入 case_id，则对已有记录执行覆盖更新，保证“同题续跑”可复用最新提示词。
        """
        record_id = case_id or str(uuid4())

        metadata: Dict[str, Any] = {
            "original_question": original_question,
            "optimized_template": optimized_template,
            "question_type": question_type,
            "evolution_turns": int(evolution_turns),
        }

        # Chroma metadata 要求可序列化基础类型；推理链这里转成 JSON 字符串保存。
        if reasoning_chain is not None:
            metadata["reasoning_chain"] = json.dumps(reasoning_chain, ensure_ascii=False)

        if extra_metadata:
            for key, value in extra_metadata.items():
                # Chroma metadata 不接受 None，这里直接跳过空值。
                if value is None:
                    continue
                if isinstance(value, (str, int, float, bool)):
                    metadata[key] = value
                else:
                    metadata[key] = json.dumps(value, ensure_ascii=False)

        self.collection.upsert(
            ids=[record_id],
            documents=[original_question],
            metadatas=[metadata],
        )
        return record_id

    def upsert_case(
        self,
        *,
        original_question: str,
        optimized_template: str,
        question_type: str,
        evolution_turns: int,
        reasoning_chain: Optional[List[Dict[str, Any]]] = None,
        case_id: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """稳定统一接口：写入或覆盖一个案例。"""
        return self.save_case(
            original_question=original_question,
            optimized_template=optimized_template,
            question_type=question_type,
            evolution_turns=evolution_turns,
            reasoning_chain=reasoning_chain,
            case_id=case_id,
            extra_metadata=extra_metadata,
        )

    def search_similar(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        检索与 query 最相似的历史案例。

        返回格式：
        [
          {
            "id": "...",
            "distance": 0.12,
            "similarity": 0.88,
            "metadata": {...},
            "document": "..."
          }
        ]

        说明：
        - 当 hnsw:space=cosine 时，distance 越小越相似。
        - 这里提供一个近似相似度：similarity = 1 - distance（便于业务阈值判断）。
        """
        if top_k <= 0:
            return []

        result = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        output: List[Dict[str, Any]] = []
        for item_id, doc, meta, dist in zip(ids, docs, metas, dists):
            distance = float(dist)
            output.append(
                {
                    "id": item_id,
                    "distance": distance,
                    "similarity": max(0.0, 1.0 - distance),
                    "metadata": meta or {},
                    "document": doc,
                }
            )
        return output

    def retrieve_candidates(
        self,
        *,
        query: str,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """稳定统一接口：检索相似案例列表。"""
        return self.search_similar(query=query, top_k=top_k)

    def find_similar_case(
        self,
        query: str,
        threshold: float = 0.9,
        top_k: int = 1,
        exclude_case_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """返回满足相似度阈值的首个案例，否则返回 None。"""
        candidates = self.search_similar(query=query, top_k=top_k)
        for item in candidates:
            if exclude_case_id and item.get("id") == exclude_case_id:
                continue
            if float(item.get("similarity", 0.0)) >= threshold:
                return item
        return None

    def match_case(
        self,
        *,
        query: str,
        threshold: float = 0.9,
        top_k: int = 1,
        exclude_case_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """稳定统一接口：返回首个满足阈值的相似案例。"""
        return self.find_similar_case(
            query=query,
            threshold=threshold,
            top_k=top_k,
            exclude_case_id=exclude_case_id,
        )

    def count(self) -> int:
        """返回当前集合中的样本数量。"""
        return self.collection.count()

    def list_cases(self, limit: int = 200) -> List[Dict[str, Any]]:
        """
        列出知识库中的历史案例（用于前端可视化）。

        返回字段：
        - id
        - document（原始问题）
        - metadata（包含模板、类型、演化轮次等）
        """
        if limit <= 0:
            return []

        result = self.collection.get(
            limit=limit,
            include=["documents", "metadatas"],
        )

        ids = result.get("ids", [])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])

        rows: List[Dict[str, Any]] = []
        for item_id, doc, meta in zip(ids, documents, metadatas):
            rows.append(
                {
                    "id": item_id,
                    "document": doc,
                    "metadata": meta or {},
                }
            )
        return rows

    def reset_collection(self) -> None:
        """
        清空并重建集合。

        主要用于：
        - 开发阶段重复实验
        - Streamlit 中的“重置知识库”按钮
        """
        self.client.delete_collection(self.config.collection_name)
        self.collection = self._init_collection()


def _run_minimal_smoke_test() -> None:
    """
    最小自测（可手动运行）：

    覆盖点：
    1) Chroma 持久化初始化
    2) Embedding 编码与样本写入
    3) 相似度检索返回
    """
    test_dir = Path("/usrhome/junrong/agent-sys/.tmp_chroma_smoke")
    if test_dir.exists():
        shutil.rmtree(test_dir)

    config = MemoryManagerConfig(
        persist_dir=str(test_dir),
        collection_name="prompt_knowledge_base_smoke",
        embedding_model_name="BAAI/bge-m3",
    )
    manager = MemoryManager(config)

    manager.save_case(
        original_question="已知三角形三边，如何判断是否为直角三角形？",
        optimized_template="请先设三边为 a,b,c 并排序，再使用勾股定理进行判断。",
        question_type="逻辑推理",
        evolution_turns=2,
        reasoning_chain=[{"turn": 1, "critique": "需先排序边长"}],
    )

    results = manager.search_similar("怎么判断一个三角形是不是直角三角形？", top_k=1)
    assert len(results) >= 1, "最小自测失败：未检索到任何记录。"
    assert "optimized_template" in results[0]["metadata"], "最小自测失败：metadata 字段不完整。"

    print("[memory_manager] 最小自测通过。检索结果示例：")
    print(results[0])


if __name__ == "__main__":
    _run_minimal_smoke_test()