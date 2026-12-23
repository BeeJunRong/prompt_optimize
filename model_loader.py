"""
模型加载模块（Phase 1 - T1.2）

目标：
1. 加载 Qwen2.5-7B-Instruct（支持 4-bit 量化）。
2. 封装为 LangChain 可直接调用的 LLM 接口。
3. 提供统一配置入口，便于后续在 Streamlit 中接入参数面板。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import os

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    pipeline,
)

# LangChain 对 HuggingFace pipeline 的标准适配器
from langchain_huggingface import HuggingFacePipeline


def _get_default_model_path() -> str:
    """
    获取默认模型路径。

    优先使用用户本地模型目录，若目录不存在则回退到 HuggingFace 仓库名。
    """
    local_path = Path("/usrhome/junrong/agent-sys/Qwen2.5-7B-Instruct")
    return str(local_path) if local_path.exists() else "Qwen/Qwen2.5-7B-Instruct"


@dataclass
class ModelLoaderConfig:
    """
    模型加载配置。

    字段说明：
    - model_name_or_path: HuggingFace 模型名或本地模型目录。
    - use_4bit: 是否启用 4-bit 量化，节省显存（推荐 GPU 场景开启）。
    - bnb_4bit_compute_dtype: 量化计算 dtype，建议 bfloat16 / float16。
    - max_new_tokens: 生成最大长度。
    - temperature/top_p/repetition_penalty: 推理采样参数。
    - trust_remote_code: 对 Qwen 类模型通常建议开启。
    """

    model_name_or_path: str = _get_default_model_path()
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    trust_remote_code: bool = True
    preferred_cuda_index: Optional[int] = None
    gpu_memory_utilization: float = 0.85
    enable_cpu_offload: bool = True
    offload_folder: str = "./offload"
    context_window: int = 4096
    enable_input_truncation: bool = True
    force_cpu: bool = False


def _resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    """把字符串形式的 dtype 映射为 torch.dtype。"""
    name = dtype_name.lower().strip()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"不支持的 dtype: {dtype_name}")


def _build_quantization_config(config: ModelLoaderConfig) -> Optional[BitsAndBytesConfig]:
    """
    根据配置构建 BitsAndBytes 量化参数。

    说明：
    - 当机器没有可用 CUDA 时，自动关闭 4-bit，避免无意义报错。
    - 4-bit 量化使用 nf4 + double quant，适合大模型推理。
    """
    if config.force_cpu:
        return None

    if not config.use_4bit:
        return None

    if not torch.cuda.is_available():
        print("[model_loader] 未检测到 CUDA，将自动关闭 4-bit 量化并回退到非量化加载。")
        return None

    compute_dtype = _resolve_torch_dtype(config.bnb_4bit_compute_dtype)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def _pick_best_cuda_device(preferred_cuda_index: Optional[int] = None) -> Optional[int]:
    """
    自动选择空闲显存最大的 GPU，或使用指定 GPU。
    """
    if not torch.cuda.is_available():
        return None

    device_count = torch.cuda.device_count()
    if preferred_cuda_index is not None and 0 <= preferred_cuda_index < device_count:
        return preferred_cuda_index

    best_idx = None
    best_free = -1
    for idx in range(device_count):
        try:
            free_bytes, _ = torch.cuda.mem_get_info(idx)
            if free_bytes > best_free:
                best_free = free_bytes
                best_idx = idx
        except Exception as e:
            # Ignore OOM errors from mem_get_info on cards that are completely fully loaded
            pass
    
    # If all GPUs throw exception, fallback to index 0 (or whichever is available if somehow needed)
    return best_idx if best_idx is not None else 0


def _build_max_memory_map(cuda_index: Optional[int], utilization: float) -> Optional[Dict[Any, str]]:
    """
    构建 Transformers 的 max_memory 参数，限制模型在 GPU 上的最大占用，降低 OOM 概率。
    """
    if cuda_index is None:
        return None

    utilization = min(max(utilization, 0.1), 0.95)
    free_bytes, _ = torch.cuda.mem_get_info(cuda_index)
    alloc_gib = max(1, int((free_bytes / (1024**3)) * utilization))
    return {cuda_index: f"{alloc_gib}GiB", "cpu": "120GiB"}


def _has_enough_free_cuda_memory(cuda_index: Optional[int], min_free_gib: int = 6) -> bool:
    """
    判断指定 GPU 是否具备最小可用显存。

    经验值：Qwen2.5-7B 4-bit 在加载阶段仍有瞬时峰值，
    空闲显存低于约 6GiB 时非常容易在量化过程中 OOM。
    """
    if cuda_index is None:
        return False
    free_bytes, _ = torch.cuda.mem_get_info(cuda_index)
    return (free_bytes / (1024**3)) >= min_free_gib


def load_qwen_model(
    config: Optional[ModelLoaderConfig] = None,
) -> Tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """
    加载 Qwen 模型与 tokenizer。

    返回：
    - tokenizer
    - model

    设计要点：
    - 支持本地路径与远端仓库。
    - 默认 device_map="auto"，自动把权重分配到可用设备。
    - 在无 GPU 环境下自动使用 CPU 推理（速度较慢，仅用于开发调试）。
    """
    config = config or ModelLoaderConfig()
    quantization_config = _build_quantization_config(config)
    selected_cuda = None if config.force_cpu else _pick_best_cuda_device(config.preferred_cuda_index)
    max_memory = _build_max_memory_map(selected_cuda, config.gpu_memory_utilization)

    # 当所有可见卡都过于拥挤时，提前降级，避免在 4-bit 量化阶段直接 OOM。
    if quantization_config is not None and not _has_enough_free_cuda_memory(selected_cuda):
        print("[model_loader] 当前可用 GPU 空闲显存不足，已自动关闭 4-bit 并走 CPU/GPU 混合加载。")
        quantization_config = None

    # 可选：将 PyTorch 显存分配策略切换为可扩展分段，减少碎片化导致的 OOM。
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
    )

    # 当不使用 4-bit 且有 GPU 时，优先使用 bf16（若显卡支持）或 fp16
    if config.force_cpu:
        torch_dtype = torch.float32
    elif torch.cuda.is_available() and quantization_config is None:
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        torch_dtype = torch.float32 if not torch.cuda.is_available() else torch.float16

    # 第一阶段：优先尝试 4-bit + 自动设备映射（性能优先）。
    # 若因显存不足失败，则进入降级重试路径。
    try:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=config.trust_remote_code,
            device_map="cpu" if config.force_cpu else "auto",
            max_memory=max_memory,
            offload_folder=config.offload_folder if config.enable_cpu_offload else None,
            low_cpu_mem_usage=True,
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
        )
    except torch.OutOfMemoryError:
        print("[model_loader] 首次加载触发 OOM，开始降级重试：禁用 4-bit 并启用 CPU offload。")
        torch.cuda.empty_cache()

        fallback_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=config.trust_remote_code,
            device_map="auto" if torch.cuda.is_available() else "cpu",
            max_memory=max_memory,
            offload_folder=config.offload_folder,
            low_cpu_mem_usage=True,
            quantization_config=None,
            torch_dtype=fallback_dtype,
        )

    model.eval()
    return tokenizer, model


def build_generation_kwargs(config: ModelLoaderConfig) -> Dict[str, Any]:
    """构建统一的生成参数字典，便于集中维护。"""
    return {
        "max_new_tokens": config.max_new_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "repetition_penalty": config.repetition_penalty,
        "do_sample": config.temperature > 0,
    }


def build_langchain_llm(config: Optional[ModelLoaderConfig] = None) -> HuggingFacePipeline:
    """
    构建 LangChain 可调用的 LLM 对象。

    使用方式（后续模块可直接调用）：
        llm = build_langchain_llm(config)
        result = llm.invoke("请解释一下牛顿第二定律")
    """
    config = config or ModelLoaderConfig()
    tokenizer, model = load_qwen_model(config)

    # 把上下文窗口限制写入 tokenizer，而不是作为生成参数 max_length 传给 pipeline，
    # 以避免与 max_new_tokens 同时设置时触发告警。
    if config.enable_input_truncation:
        tokenizer.model_max_length = config.context_window

    text_gen_pipeline = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
        truncation=config.enable_input_truncation,
        **build_generation_kwargs(config),
    )

    # 通过 LangChain 官方适配器封装，便于接入 LCEL / Chain / Agent
    return HuggingFacePipeline(pipeline=text_gen_pipeline)


if __name__ == "__main__":
    """
    本地快速自检入口：
    1) 可先把 model_name_or_path 改为本地目录（更快）。
    2) 运行后会打印一条简单问答结果，验证加载链路是否可用。
    """
    local_model_path = Path(__file__).parent / "Qwen2.5-7B-Instruct"
    model_path = str(local_model_path) if local_model_path.exists() else "Qwen/Qwen2.5-7B-Instruct"

    cfg = ModelLoaderConfig(
        model_name_or_path=model_path,
        use_4bit=True,
        # 自检时把生成长度设短，降低首轮显存与耗时。
        max_new_tokens=64,
        temperature=0.2,
        # 如你想固定卡号可改成例如 0/1/2；None 表示自动挑选空闲最多的卡。
        preferred_cuda_index=None,
    )

    llm = build_langchain_llm(cfg)
    output = llm.invoke("马斯克的成就有什么？")
    print("\n[模型输出]\n", output)