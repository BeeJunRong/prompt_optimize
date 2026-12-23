"""
同模型对比脚本：Baseline vs QRR。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from main_loop import QRRMainLoop, MainLoopConfig, QRRResult
from model_loader import ModelLoaderConfig, build_langchain_llm
from optimizer import PromptOptimizer
from questioner import Questioner
from reflector import Reflector


def _read_jsonl_questions(path: str) -> List[str]:
    questions: List[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                for key in ["question", "input", "query", "text", "prompt"]:
                    value = obj.get(key)
                    if isinstance(value, str) and value.strip():
                        questions.append(value.strip())
                        break
            elif isinstance(obj, str) and obj.strip():
                questions.append(obj.strip())
        except json.JSONDecodeError:
            questions.append(line)
    return questions


def _quick_quality_flags(answer: str) -> Dict[str, bool]:
    text = answer or ""
    return {
        "has_conclusion": "结论" in text,
        "has_steps": ("步骤" in text) or ("1." in text) or ("1)" in text),
        "has_assumption_or_boundary": ("假设" in text) or ("边界" in text),
        "has_counterexample": "反例" in text,
    }


def compare_one_question(
    llm: Any,
    question: str,
    max_turns: int,
) -> Dict[str, Any]:
    baseline_answer = llm.invoke(question).strip()

    qrr_loop = QRRMainLoop(
        config=MainLoopConfig(
            max_turns=max_turns,
            enable_questioner_retrieval=False,
            enable_memory_save=False,
        ),
        questioner=Questioner(llm=llm),
        reflector=Reflector(llm=llm),
        optimizer=PromptOptimizer(llm=llm),
    )
    qrr_result: QRRResult = qrr_loop.run(question=question, question_type="对比实验")

    baseline_flags = _quick_quality_flags(baseline_answer)
    qrr_flags = _quick_quality_flags(qrr_result.final_answer)

    return {
        "question": question,
        "baseline": {
            "answer": baseline_answer,
            "quality_flags": baseline_flags,
        },
        "qrr": {
            "answer": qrr_result.final_answer,
            "total_turns": qrr_result.total_turns,
            "is_pass": qrr_result.is_pass,
            "history": qrr_result.history,
            "quality_flags": qrr_flags,
        },
    }


def build_questions(args: argparse.Namespace) -> List[str]:
    if args.input_jsonl:
        return _read_jsonl_questions(args.input_jsonl)
    if args.question:
        return [args.question.strip()]
    return ["地面湿了是否必然下雨？请区分必要条件与充分条件并给出至少一个反例。"]


def main() -> None:
    parser = argparse.ArgumentParser(description="同模型对比：Baseline vs QRR")
    parser.add_argument("--question", type=str, default="", help="单个问题文本")
    parser.add_argument("--input-jsonl", type=str, default="", help="批量问题 JSONL 文件")
    parser.add_argument("--max-turns", type=int, default=3, help="QRR 最大迭代轮次")
    parser.add_argument(
        "--output",
        type=str,
        default="/usrhome/junrong/agent-sys/outputs/baseline_vs_qrr_results.json",
        help="对比结果输出 JSON 文件路径",
    )
    args = parser.parse_args()

    questions = build_questions(args)
    if not questions:
        raise ValueError("未获取到可用问题，请检查 --question 或 --input-jsonl。")

    llm = build_langchain_llm(
        ModelLoaderConfig(
            max_new_tokens=384,
            context_window=3072,
            temperature=0.2,
        )
    )

    records: List[Dict[str, Any]] = []
    for idx, q in enumerate(questions, start=1):
        print(f"\n[Compare] {idx}/{len(questions)}")
        print(f"Question: {q}")
        record = compare_one_question(llm=llm, question=q, max_turns=args.max_turns)
        records.append(record)

        print("- Baseline quality flags:", record["baseline"]["quality_flags"])
        print("- QRR quality flags:", record["qrr"]["quality_flags"])
        print("- QRR total_turns:", record["qrr"]["total_turns"], "is_pass:", record["qrr"]["is_pass"])

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_questions": len(records),
        "max_turns": args.max_turns,
        "records": records,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[Done] 对比完成")
    print("输出文件:", output_path)


if __name__ == "__main__":
    main()