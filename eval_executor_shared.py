from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional


def run_eval_sample(
    *,
    prompt: str,
    qrr_question: str,
    choices: List[Dict[str, str]],
    gt: str,
    dataset_type: str,
    timeout_sec: int,
    run_with_timeout: Callable[[Callable[[], Any], int], Any],
    baseline_infer: Callable[[str], Any],
    qrr_infer: Callable[[str, str, str], Any],
    llm_output_to_text: Callable[[Any], str],
    extract_choice_label: Callable[[str, List[Dict[str, str]]], str],
) -> Dict[str, Any]:
    """执行单样本 baseline + QRR 评测，返回统一结果结构。"""
    result: Dict[str, Any] = {
        "status": "ok",
        "error_stage": "",
        "exception": None,
        "baseline_answer_raw": "",
        "baseline_answer": "",
        "baseline_pred": "",
        "baseline_hit": False,
        "qrr_result": None,
        "qrr_answer": "",
        "qrr_pred": "",
        "qrr_hit": False,
        "qrr_is_pass": False,
        "qrr_total_turns": 0,
        "baseline_sec": 0.0,
        "qrr_sec": 0.0,
        "sample_sec": 0.0,
    }

    sample_t0 = time.perf_counter()
    try:
        baseline_t0 = time.perf_counter()
        baseline_answer_raw = run_with_timeout(lambda: baseline_infer(prompt), timeout_sec)
        result["baseline_sec"] = time.perf_counter() - baseline_t0
        baseline_answer = llm_output_to_text(baseline_answer_raw)
        baseline_pred = extract_choice_label(baseline_answer, choices)
        baseline_hit = baseline_pred == gt

        result["baseline_answer_raw"] = baseline_answer_raw
        result["baseline_answer"] = baseline_answer
        result["baseline_pred"] = baseline_pred
        result["baseline_hit"] = baseline_hit
    except Exception as exc:
        result["status"] = "error"
        result["error_stage"] = "baseline"
        result["exception"] = exc
        result["sample_sec"] = time.perf_counter() - sample_t0
        return result

    try:
        qrr_t0 = time.perf_counter()
        qrr_result = run_with_timeout(
            lambda: qrr_infer(qrr_question, dataset_type, gt),
            timeout_sec,
        )
        result["qrr_sec"] = time.perf_counter() - qrr_t0
        qrr_answer = llm_output_to_text(getattr(qrr_result, "final_answer", ""))
        qrr_pred = extract_choice_label(qrr_answer, choices)
        qrr_hit = qrr_pred == gt
        qrr_is_pass = bool(getattr(qrr_result, "is_pass", False))
        qrr_total_turns = int(getattr(qrr_result, "total_turns", 0) or 0)

        result["qrr_result"] = qrr_result
        result["qrr_answer"] = qrr_answer
        result["qrr_pred"] = qrr_pred
        result["qrr_hit"] = qrr_hit
        result["qrr_is_pass"] = qrr_is_pass
        result["qrr_total_turns"] = qrr_total_turns
    except Exception as exc:
        result["status"] = "error"
        result["error_stage"] = "qrr"
        result["exception"] = exc

    result["sample_sec"] = time.perf_counter() - sample_t0
    return result
