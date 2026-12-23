"""
Phase 5 - QRR Case Study 脚本

功能：
1. 预置 3 个典型逻辑难题进行迭代验证。
2. 统计每题是否通过、迭代轮次、最终答案。
3. 结果输出到 outputs/case_study_results.json。

使用示例：
    python run_case_study.py --dry-run
    python run_case_study.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from main_loop import QRRMainLoop, MainLoopConfig, QRRResult


CASE_STUDIES: List[Dict[str, str]] = [
    {
        "id": "case_logic_001",
        "title": "真假话囚徒门问题",
        "question": "有两扇门，一扇通生路一扇通死路，两个守卫一个只说真话一个只说假话。只能问一个问题给其中一个守卫，如何确定生路？",
    },
    {
        "id": "case_logic_002",
        "title": "条件反转陷阱",
        "question": "已知‘如果下雨则地面湿’，现在地面湿了，是否一定下雨？请给出严谨判断并说明反例。",
    },
    {
        "id": "case_logic_003",
        "title": "集合与量词陷阱",
        "question": "命题‘所有会飞的鸟都会下蛋’是否成立？请识别量词与例外情况后作答。",
    },
]


def _build_fake_loop() -> QRRMainLoop:
    """构建 dry-run 用主循环（不加载真实大模型）。"""
    from langchain_core.language_models.fake import FakeListLLM

    from optimizer import PromptOptimizer
    from questioner import Questioner
    from reflector import Reflector

    q_llm = FakeListLLM(responses=["这是一个占位答案。"] * 10)
    r_llm = FakeListLLM(responses=["[PASS]"] * 10)
    o_llm = FakeListLLM(responses=["这是占位优化提示词。"] * 10)

    return QRRMainLoop(
        config=MainLoopConfig(max_turns=3, enable_questioner_retrieval=False, enable_memory_save=False),
        questioner=Questioner(llm=q_llm),
        reflector=Reflector(llm=r_llm),
        optimizer=PromptOptimizer(llm=o_llm),
    )


def _build_real_loop(max_turns: int) -> QRRMainLoop:
    """构建真实运行主循环。"""
    # 离线环境默认关闭检索与写库，避免因 embedding 模型联网拉取造成阻塞。
    return QRRMainLoop(
        config=MainLoopConfig(
            max_turns=max_turns,
            enable_questioner_retrieval=False,
            enable_memory_save=False,
        )
    )


def run_case_study(dry_run: bool = False, max_turns: int = 3) -> Dict[str, Any]:
    """执行 Case Study 并返回完整结果。"""
    loop = _build_fake_loop() if dry_run else _build_real_loop(max_turns=max_turns)

    records: List[Dict[str, Any]] = []
    for item in CASE_STUDIES:
        result: QRRResult = loop.run(question=item["question"], question_type="逻辑陷阱题")
        records.append(
            {
                "id": item["id"],
                "title": item["title"],
                "question": item["question"],
                "is_pass": result.is_pass,
                "total_turns": result.total_turns,
                "final_answer": result.final_answer,
            }
        )

    pass_count = sum(1 for r in records if r["is_pass"])
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "total_cases": len(records),
        "pass_count": pass_count,
        "pass_rate": round(pass_count / len(records), 4) if records else 0.0,
        "records": records,
    }
    return summary


def _save_results(payload: Dict[str, Any]) -> Path:
    """保存结果到 outputs 目录。"""
    output_dir = Path("/usrhome/junrong/agent-sys/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "case_study_results.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def _run_minimal_unit_test() -> None:
    """最小单元测试：使用 dry-run 验证脚本流程。"""
    result = run_case_study(dry_run=True, max_turns=2)
    assert result["total_cases"] == 3, "Case 数量应为 3"
    assert isinstance(result["records"], list) and len(result["records"]) == 3, "records 长度异常"
    assert all("final_answer" in item for item in result["records"]), "缺少 final_answer 字段"

    path = _save_results(result)
    assert path.exists(), "结果文件未生成"
    print("[run_case_study] 最小单元测试通过。")
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 QRR Case Study（3个典型难题）")
    parser.add_argument("--dry-run", action="store_true", help="使用 Fake LLM 快速验证流程")
    parser.add_argument("--max-turns", type=int, default=3, help="最大迭代轮次")
    parser.add_argument("--test", action="store_true", help="仅运行最小单元测试")
    args = parser.parse_args()

    if args.test:
        _run_minimal_unit_test()
        return

    result = run_case_study(dry_run=args.dry_run, max_turns=args.max_turns)
    output_path = _save_results(result)
    print("[run_case_study] 运行完成：")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))
    print(f"结果文件: {output_path}")


if __name__ == "__main__":
    main()