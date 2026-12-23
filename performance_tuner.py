"""
Phase 5 - T5.2 性能调优工具

目标：
1. 根据硬件状态给出安全推理参数建议。
2. 控制 Prompt 长度与 Context Window，降低 OOM 风险。

输出内容：
- recommended_max_turns
- recommended_context_window
- recommended_max_new_tokens
- recommended_gpu_memory_utilization
- prompt_truncate_chars
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class RuntimeHints:
    """运行时硬件提示。"""

    cuda_available: bool
    free_gib: float
    total_gib: float


@dataclass
class TuningRecommendation:
    """调优建议结果。"""

    recommended_max_turns: int
    recommended_context_window: int
    recommended_max_new_tokens: int
    recommended_gpu_memory_utilization: float
    prompt_truncate_chars: int
    notes: str


def detect_runtime_hints() -> RuntimeHints:
    """探测当前 GPU 显存状态。"""
    try:
        import torch

        if torch.cuda.is_available():
            # 仅看当前空闲最多的一张卡
            best_free = -1
            best_total = 0
            for idx in range(torch.cuda.device_count()):
                free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
                if free_bytes > best_free:
                    best_free = free_bytes
                    best_total = total_bytes
            return RuntimeHints(
                cuda_available=True,
                free_gib=best_free / (1024**3),
                total_gib=best_total / (1024**3),
            )
    except Exception:
        pass

    return RuntimeHints(cuda_available=False, free_gib=0.0, total_gib=0.0)


def recommend_settings(hints: RuntimeHints, max_turns: int = 3) -> TuningRecommendation:
    """根据硬件信息生成保守可用的建议参数。"""
    if not hints.cuda_available:
        return TuningRecommendation(
            recommended_max_turns=min(max_turns, 2),
            recommended_context_window=2048,
            recommended_max_new_tokens=256,
            recommended_gpu_memory_utilization=0.0,
            prompt_truncate_chars=3000,
            notes="未检测到可用 CUDA，建议走 CPU 调试参数。",
        )

    free = hints.free_gib

    if free >= 20:
        return TuningRecommendation(
            recommended_max_turns=max_turns,
            recommended_context_window=4096,
            recommended_max_new_tokens=512,
            recommended_gpu_memory_utilization=0.9,
            prompt_truncate_chars=6000,
            notes="显存较充足，可使用标准配置。",
        )
    if free >= 12:
        return TuningRecommendation(
            recommended_max_turns=min(max_turns, 3),
            recommended_context_window=3072,
            recommended_max_new_tokens=384,
            recommended_gpu_memory_utilization=0.85,
            prompt_truncate_chars=4500,
            notes="显存中等，建议适度缩短上下文窗口。",
        )
    if free >= 8:
        return TuningRecommendation(
            recommended_max_turns=min(max_turns, 2),
            recommended_context_window=2048,
            recommended_max_new_tokens=256,
            recommended_gpu_memory_utilization=0.8,
            prompt_truncate_chars=3200,
            notes="显存偏紧，建议减少轮次并控制输出长度。",
        )

    return TuningRecommendation(
        recommended_max_turns=1,
        recommended_context_window=1536,
        recommended_max_new_tokens=128,
        recommended_gpu_memory_utilization=0.75,
        prompt_truncate_chars=2200,
        notes="显存非常紧张，建议仅做短上下文验证。",
    )


def _run_minimal_unit_test() -> None:
    """最小单元测试。"""
    cpu_hints = RuntimeHints(cuda_available=False, free_gib=0.0, total_gib=0.0)
    cpu_rec = recommend_settings(cpu_hints, max_turns=3)
    assert cpu_rec.recommended_context_window == 2048, "CPU 推荐 context_window 异常"

    gpu_hints = RuntimeHints(cuda_available=True, free_gib=10.0, total_gib=24.0)
    gpu_rec = recommend_settings(gpu_hints, max_turns=3)
    assert gpu_rec.recommended_context_window in {2048, 3072}, "GPU 推荐 context_window 异常"
    assert gpu_rec.recommended_max_new_tokens <= 384, "GPU 推荐 max_new_tokens 偏大"

    print("[performance_tuner] 最小单元测试通过。")


def main() -> None:
    parser = argparse.ArgumentParser(description="QRR 推理参数调优建议")
    parser.add_argument("--max-turns", type=int, default=3, help="目标最大迭代轮次")
    parser.add_argument("--test", action="store_true", help="仅运行最小单元测试")
    args = parser.parse_args()

    if args.test:
        _run_minimal_unit_test()
        return

    hints = detect_runtime_hints()
    recommendation = recommend_settings(hints, max_turns=args.max_turns)
    payload: Dict[str, Any] = {
        "runtime_hints": asdict(hints),
        "recommendation": asdict(recommendation),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()