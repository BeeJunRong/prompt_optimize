"""
QRR-Framework Streamlit 前端（Phase 4）

已实现：
1) 左右分栏布局：左侧参数配置，右侧问答交互。
2) 过程可视化：使用 st.expander 展示每轮 Prompt 演化与反思内容。
3) 数据集测试接口：支持上传 .jsonl 文件并批量跑测。
"""

from __future__ import annotations

import os
import json
import re
import tempfile
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

# 关闭 Streamlit 遥测，避免浏览器 Tracking Prevention 反复报错干扰诊断。
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import streamlit as st
import streamlit.components.v1 as components

from main_loop import QRRMainLoop, MainLoopConfig
from memory_manager import MemoryManager
from model_loader import ModelLoaderConfig, build_langchain_llm
from optimizer import PromptOptimizer
from performance_tuner import detect_runtime_hints, recommend_settings
from questioner import Questioner
from reflector import Reflector
from eval_shared import as_ui_chunk_rows, build_chunk_accuracy_core, save_chunk_accuracy_curve_png
from eval_runtime_shared import append_eval_log, load_partial_state
from eval_executor_shared import run_eval_sample
from compare_baseline_vs_qrr import compare_one_question
from run_case_study import run_case_study
from template_extractor import TemplateExtractor
from vision_captioner import VisionCaptioner, VisionCaptionerConfig


def _safe_get_question(item: Dict[str, Any]) -> str:
    """从 JSONL 记录中尽可能提取问题字段。"""
    for key in ["question", "input", "query", "prompt", "text"]:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _parse_jsonl_questions(uploaded_bytes: bytes) -> List[str]:
    """解析上传的 JSONL 文件并返回问题列表。"""
    questions: List[str] = []
    text = uploaded_bytes.decode("utf-8", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                question = _safe_get_question(obj)
                if question:
                    questions.append(question)
            elif isinstance(obj, str) and obj.strip():
                questions.append(obj.strip())
        except json.JSONDecodeError:
            # 兼容“每行纯文本问题”的场景
            questions.append(line)
    return questions


def _parse_strategyqa(uploaded_bytes: bytes) -> List[Dict[str, Any]]:
    """解析 StrategyQA JSON（数组）或 JSONL，统一为二分类 A/B 结构。"""
    rows: List[Dict[str, Any]] = []
    text = uploaded_bytes.decode("utf-8", errors="ignore")
    raw_items: List[Any] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            raw_items = parsed
        elif isinstance(parsed, dict):
            raw_items = [parsed]
    except json.JSONDecodeError:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw_items.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    for obj in raw_items:
        if not isinstance(obj, dict):
            continue
        question = str(obj.get("question", "")).strip()
        if not question:
            continue
        
        ans = obj.get("answer", None)
        answer_key = ""
        if isinstance(ans, bool):
            answer_key = "A" if ans else "B"
        elif isinstance(ans, str):
            low = ans.strip().lower()
            if low in {"true", "yes", "1", "a"}:
                answer_key = "A"
            elif low in {"false", "no", "0", "b"}:
                answer_key = "B"
        
        if not answer_key:
            continue
            
        rows.append({
            "id": str(obj.get("qid", obj.get("id", ""))).strip(),
            "stem": question,  # map to 'stem' for compatibility
            "choices": [{"label": "A", "text": "yes"}, {"label": "B", "text": "no"}],
            "answerKey": answer_key
        })
    return rows


def _parse_commonsenseqa(uploaded_bytes: bytes) -> List[Dict[str, Any]]:
    """解析 CommonsenseQA 格式的 JSONL。"""
    rows: List[Dict[str, Any]] = []
    text = uploaded_bytes.decode("utf-8", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        answer_key = obj.get("answerKey")
        q = obj.get("question", {})
        stem = q.get("stem", "")
        choices = q.get("choices", [])
        if not answer_key or not stem or not choices:
            continue

        norm_choices: List[Dict[str, str]] = []
        for item in choices:
            label = str(item.get("label", "")).strip()
            choice_text = str(item.get("text", "")).strip()
            if label and choice_text:
                norm_choices.append({"label": label, "text": choice_text})

        if norm_choices:
            rows.append(
                {
                    "id": obj.get("id", ""),
                    "stem": stem,
                    "choices": norm_choices,
                    "answerKey": str(answer_key).strip(),
                }
            )
    return rows


def _build_strategyqa_prompt(stem: str) -> str:
    return (
        "你是常识判断助手。请根据问题判断真伪。\n"
        "只输出一个大写字母（A/B），不要输出其他文字。\n\n"
        f"题目：{stem}\n"
        "选项：\n"
        "A. yes\n"
        "B. no"
    )

def _build_mcq_prompt(stem: str, choices: List[Dict[str, str]]) -> str:
    """构建单选题提示词，要求只输出选项字母。"""
    choice_lines = [f"{item['label']}. {item['text']}" for item in choices]
    return (
        "你是常识推理答题助手。请从给定选项中选出唯一最合理答案。\n"
        "只输出一个大写字母（A/B/C/D/E），不要输出其他文字。\n\n"
        f"题目：{stem}\n"
        "选项：\n"
        + "\n".join(choice_lines)
    )


def _extract_choice_label_strict(answer: str) -> str:
    """严格提取：仅当输出为单个大写字母时返回标签。"""
    m = re.match(r"^\s*([A-E])\s*$", (answer or "").upper())
    return m.group(1) if m else ""


def _extract_choice_label(answer: str, choices: List[Dict[str, str]]) -> str:
    """宽松提取：用于兼容历史污染输出。"""
    text = (answer or "").strip().upper()

    # 优先匹配独立字母 A-E
    m = re.search(r"\b([A-E])\b", text)
    if m:
        return m.group(1)

    # 回退：按选项文本匹配
    low = (answer or "").lower()
    for item in choices:
        if item["text"].lower() in low:
            return item["label"].upper()

    return ""


def _clip_text(text: Any, max_chars: int = 600) -> str:
    """裁剪超长文本，避免会话状态和表格渲染过重。"""
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + " ...[truncated]"


def _build_chunk_accuracy_rows(details: List[Dict[str, Any]], chunk_size: int = 100) -> List[Dict[str, Any]]:
    """
    基于评测明细构建分段准确率（默认每 100 题）。

    返回示例：
    [
      {
        "区间": "1-100",
        "样本数": 100,
        "Baseline准确率": 0.73,
        "QRR准确率": 0.76,
      },
      ...
    ]
    """
    return as_ui_chunk_rows(build_chunk_accuracy_core(details=details, chunk_size=chunk_size))


def _save_chunk_accuracy_curve_png(
    chunk_rows: List[Dict[str, Any]],
    dataset_name: str,
    prefix: str = "chunk_acc_curve",
) -> str:
    """将每100题分段准确率曲线保存为 PNG。"""
    output_dir = Path("/usrhome/junrong/agent-sys/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ds_tag = re.sub(r"[^a-zA-Z0-9_\-]", "_", dataset_name or "dataset")
    output_path = output_dir / f"{prefix}_{ds_tag}_{ts}.png"

    save_chunk_accuracy_curve_png(
        rows=chunk_rows,
        output_path=output_path,
        dataset_name=dataset_name,
        range_key="区间",
        baseline_key="Baseline准确率",
        qrr_key="QRR准确率",
    )
    return str(output_path)


def _run_with_timeout(func: Any, timeout_sec: int) -> Any:
    """在线程中执行函数，超时抛出 TimeoutError。"""
    with ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(func)
        return future.result(timeout=timeout_sec)


def _is_fatal_cuda_error(exc: Exception) -> bool:
    """判断是否为会污染后续推理状态的 CUDA 致命错误。"""
    msg = str(exc).lower()
    keys = [
        "device-side assert triggered",
        "cuda error",
        "probability tensor contains either",
        "nan",
        "inf",
    ]
    return any(k in msg for k in keys)


def _run_eval_with_live_updates(
    loop: QRRMainLoop,
    samples: List[Dict[str, Any]],
    max_turns: int,
    log_path: str,
    dataset_type: str = "CommonsenseQA",
    initial_state: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    运行 CommonsenseQA 评测（实时刷新 + 逐题容错）。

    设计目标：
    - 实时可见：每题更新进度与当前准确率。
    - 稳定性：单题异常不终止全局评测。
    - 轻量执行：评测时关闭检索/写库，减少中断概率。
    """
    total = len(samples)
    state = initial_state or {}

    baseline_correct = int(state.get("baseline_correct", 0))
    baseline_strict_correct = int(state.get("baseline_strict_correct", 0))
    qrr_correct = int(state.get("qrr_correct", state.get("atr_correct", 0)))
    qrr_pass_count = int(state.get("qrr_pass_count", state.get("atr_pass_count", 0)))
    qrr_strict_correct = int(state.get("qrr_strict_correct", state.get("atr_strict_correct", 0)))
    baseline_strict_valid = int(state.get("baseline_strict_valid", 0))
    qrr_strict_valid = int(state.get("qrr_strict_valid", state.get("atr_strict_valid", 0)))
    error_count = int(state.get("errors", 0))
    detail_rows: List[Dict[str, Any]] = list(state.get("details", []))
    started = int(state.get("started", 0))
    processed = int(state.get("processed", 0))
    interrupted = False
    interruption_reason = ""
    ui_update_interval = 2

    # 评测运行时：默认复用当前 LLM；若出现致命 CUDA 错误则自动切 CPU 继续。
    switched_to_cpu = False

    def _build_eval_runtime(force_cpu: bool = False) -> tuple[Any, QRRMainLoop]:
        if force_cpu:
            cpu_llm = build_langchain_llm(
                ModelLoaderConfig(
                    temperature=0.0,
                    max_new_tokens=8,
                    top_p=1.0,
                    repetition_penalty=1.0,
                    context_window=2048,
                    use_4bit=False,
                    force_cpu=True,
                )
            )
            llm_for_eval = cpu_llm
        else:
            llm_for_eval = loop.questioner.llm.bind(
                max_new_tokens=8,
                temperature=0.0,
                top_p=1.0,
                repetition_penalty=1.0,
                do_sample=False,
            )

        local_optimizer = PromptOptimizer(llm=llm_for_eval)
        local_eval_loop = QRRMainLoop(
            config=MainLoopConfig(
                max_turns=min(max_turns, 2),
                enable_questioner_retrieval=False,
                enable_memory_save=False,
            ),
            questioner=Questioner(llm=llm_for_eval),
            reflector=Reflector(llm=llm_for_eval, optimizer=local_optimizer),
        )
        return llm_for_eval, local_eval_loop

    shared_eval_llm, eval_loop = _build_eval_runtime(force_cpu=False)

    progress = st.progress(0.0)
    status_box = st.empty()
    metric_box = st.empty()
    table_box = st.empty()
    log_box = st.empty()
    live_logs: List[str] = []
    persistent_log_path = Path(log_path)
    partial_path = persistent_log_path.with_suffix(".partial.json")

    def _flush_partial() -> None:
        partial_payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "started": started,
            "processed": processed,
            "total": total,
            "errors": error_count,
            "baseline_correct": baseline_correct,
            "baseline_strict_correct": baseline_strict_correct,
            "baseline_strict_valid": baseline_strict_valid,
            "qrr_correct": qrr_correct,
            "qrr_pass_count": qrr_pass_count,
            "qrr_strict_correct": qrr_strict_correct,
            "qrr_strict_valid": qrr_strict_valid,
            "interrupted": interrupted,
            "interruption_reason": interruption_reason,
            "details": detail_rows,
            "log_path": str(persistent_log_path),
        }
        partial_path.write_text(
            json.dumps(partial_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _log(msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        live_logs.append(line)
        append_eval_log(persistent_log_path, line, with_timestamp=False)

    def _refresh_ui(force: bool = False) -> None:
        if not force and processed % ui_update_interval != 0:
            return
        p = (processed / total) if total else 0.0
        progress.progress(p)
        status_box.info(f"评测进行中：已开始 {started}/{total}，已完成 {processed}/{total}（错误 {error_count}）")
        if processed > 0:
            metric_box.markdown(
                f"**当前 Baseline 准确率**: {(baseline_correct / processed) * 100:.2f}% ｜ "
                f"**当前 QRR 准确率**: {(qrr_correct / processed) * 100:.2f}%\n\n"
                f"**当前 Baseline 严格准确率**: {(baseline_strict_correct / processed) * 100:.2f}% ｜ "
                f"**当前 QRR 严格准确率**: {(qrr_strict_correct / processed) * 100:.2f}%"
            )
        log_box.text_area("评测日志（实时）", "\n".join(live_logs[-40:]), height=220)

        # 表格只展示轻量字段，避免大文本/嵌套导致前端负载过高。
        ui_rows: List[Dict[str, Any]] = []
        for row in detail_rows[-20:]:
            ui_rows.append(
                {
                    "index": row.get("index"),
                    "id": row.get("id"),
                    "answerKey": row.get("answerKey"),
                    "baseline_pred": row.get("baseline_pred"),
                    "baseline_hit": row.get("baseline_hit"),
                    "qrr_pred": row.get("qrr_pred", row.get("atr_pred")),
                    "qrr_hit": row.get("qrr_hit", row.get("atr_hit")),
                    "status": row.get("status"),
                }
            )
        table_box.dataframe(ui_rows, use_container_width=True)

    if processed > 0:
        _log(f"从断点继续：started={started}, processed={processed}, total={total}")
    else:
        _log(f"评测开始：total={total}, max_turns={min(max_turns, 2)}")
    _refresh_ui(force=True)

    try:
        start_from = processed + 1
        for idx in range(start_from, total + 1):
            item = samples[idx - 1]
            started = idx
            prompt = _build_strategyqa_prompt(item["stem"]) if dataset_type == "StrategyQA" else _build_mcq_prompt(item["stem"], item["choices"])
            gt = item["answerKey"].upper()
            _log(f"开始样本 {idx}/{total}, id={item.get('id', '')}, gt={gt}")
            _flush_partial()

            eval_res = run_eval_sample(
                prompt=prompt,
                qrr_question=prompt,
                choices=item["choices"],
                gt=gt,
                dataset_type=dataset_type,
                timeout_sec=45,
                run_with_timeout=_run_with_timeout,
                baseline_infer=lambda p: shared_eval_llm.invoke(p),
                qrr_infer=lambda q, d, g: eval_loop.run(question=q, question_type=d, ground_truth=g),
                llm_output_to_text=lambda output: str(getattr(output, "content", output or "")).strip(),
                extract_choice_label=_extract_choice_label,
            )

            qrr_result = eval_res.get("qrr_result")
            baseline_answer_text = str(eval_res.get("baseline_answer", ""))
            baseline_pred = str(eval_res.get("baseline_pred", ""))
            baseline_hit = bool(eval_res.get("baseline_hit", False))
            qrr_answer = str(eval_res.get("qrr_answer", ""))
            qrr_pred = str(eval_res.get("qrr_pred", ""))
            qrr_hit = bool(eval_res.get("qrr_hit", False))
            qrr_is_pass = bool(eval_res.get("qrr_is_pass", False))

            baseline_strict_pred = _extract_choice_label_strict(str(eval_res.get("baseline_answer_raw", "")))
            baseline_strict_hit = baseline_strict_pred == gt
            qrr_strict_pred = _extract_choice_label_strict(str(qrr_answer))
            qrr_strict_hit = qrr_strict_pred == gt

            if baseline_hit:
                baseline_correct += 1
            if baseline_strict_pred:
                baseline_strict_valid += 1
            if baseline_strict_hit:
                baseline_strict_correct += 1

            if qrr_hit:
                qrr_correct += 1
            if qrr_is_pass:
                qrr_pass_count += 1
            if qrr_strict_pred:
                qrr_strict_valid += 1
            if qrr_strict_hit:
                qrr_strict_correct += 1

            if eval_res.get("status") == "ok":
                _log(
                    f"样本完成 {idx}/{total}: "
                    f"baseline_pred={baseline_pred or '-'} qrr_pred={qrr_pred or '-'} "
                    f"baseline_hit={baseline_hit} qrr_hit={qrr_hit} "
                    f"qrr_turns={int(eval_res.get('qrr_total_turns', 0))} qrr_pass={qrr_is_pass}"
                )
                status_text = "ok"
            else:
                error_count += 1
                exc = eval_res.get("exception")
                if isinstance(exc, Exception) and _is_fatal_cuda_error(exc) and not switched_to_cpu:
                    _log("检测到致命 CUDA 错误，正在切换到 CPU 继续剩余评测...")
                    try:
                        shared_eval_llm, eval_loop = _build_eval_runtime(force_cpu=True)
                        switched_to_cpu = True
                        _log("已切换到 CPU 评测模式。")
                    except Exception as switch_exc:
                        _log(f"CPU 回退失败：{type(switch_exc).__name__}: {str(switch_exc)[:160]}")

                if isinstance(exc, FuturesTimeoutError):
                    _log(f"样本超时 {idx}/{total}: 单题执行超过 45 秒，已跳过")
                    status_text = f"error: {eval_res.get('error_stage', 'stage')} timeout(45s)"
                else:
                    _log(f"样本异常 {idx}/{total}: {type(exc).__name__ if exc else 'UnknownError'}: {str(exc)[:160] if exc else ''}")
                    if exc is not None:
                        append_eval_log(
                            persistent_log_path,
                            "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=8)).rstrip(),
                            with_timestamp=False,
                        )
                    status_text = f"error: {str(exc)[:120] if exc else 'unknown'}"

            detail_rows.append(
                {
                    "index": idx,
                    "id": item.get("id", ""),
                    "stem": item.get("stem", ""),
                    "choices": item.get("choices", []),
                    "answerKey": gt,
                    "baseline_prompt": prompt,
                    "baseline_answer": _clip_text(baseline_answer_text, max_chars=500) if baseline_answer_text else "",
                    "baseline_pred": baseline_pred,
                    "baseline_hit": baseline_hit,
                    "baseline_strict_pred": baseline_strict_pred,
                    "baseline_strict_hit": baseline_strict_hit,
                    "qrr_prompt_used": (
                        qrr_result.history[0].get("prompt_before", "")
                        if qrr_result and getattr(qrr_result, "history", None)
                        else ""
                    ),
                    "qrr_answer": _clip_text(qrr_answer, max_chars=200) if qrr_answer else "",
                    "qrr_pred": qrr_pred,
                    "qrr_hit": qrr_hit,
                    "qrr_strict_pred": qrr_strict_pred,
                    "qrr_strict_hit": qrr_strict_hit,
                    "qrr_total_turns": int(eval_res.get("qrr_total_turns", 0)),
                    "qrr_is_pass": qrr_is_pass,
                    "qrr_history": [],
                    "status": status_text,
                }
            )

            processed = idx
            _refresh_ui()
            _flush_partial()
    except BaseException as exc:
        interrupted = True
        interruption_reason = f"{type(exc).__name__}: {str(exc)[:200]}"
        _log(f"评测被中断：{interruption_reason}")
        append_eval_log(persistent_log_path, traceback.format_exc(limit=8), with_timestamp=False)
        _flush_partial()

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "log_path": str(persistent_log_path),
        "partial_path": str(partial_path),
        "log_tail": live_logs[-200:],
        "started": started,
        "processed": processed,
        "interrupted": interrupted,
        "interruption_reason": interruption_reason,
        "switched_to_cpu": switched_to_cpu,
        "total": total,
        "errors": error_count,
        "baseline_correct": baseline_correct,
        "baseline_acc": (baseline_correct / total) if total else 0.0,
        "baseline_strict_correct": baseline_strict_correct,
        "baseline_strict_valid": baseline_strict_valid,
        "baseline_strict_acc": (baseline_strict_correct / total) if total else 0.0,
        "baseline_strict_valid_rate": (baseline_strict_valid / total) if total else 0.0,
        "qrr_correct": qrr_correct,
        "qrr_acc": (qrr_correct / total) if total else 0.0,
        "qrr_pass_rate": (qrr_pass_count / total) if total else 0.0,
        "qrr_pass_count": qrr_pass_count,
        "qrr_strict_correct": qrr_strict_correct,
        "qrr_strict_valid": qrr_strict_valid,
        "qrr_strict_acc": (qrr_strict_correct / total) if total else 0.0,
        "qrr_strict_valid_rate": (qrr_strict_valid / total) if total else 0.0,
        "details": detail_rows,
    }
    _log(
        "评测结束: "
        f"baseline_acc={(baseline_correct / total) if total else 0.0:.4f}, "
        f"qrr_acc={(qrr_correct / total) if total else 0.0:.4f}, errors={error_count}"
    )
    _refresh_ui(force=True)
    status_box.success("评测完成。")
    return payload


def _build_loop(
    temperature: float,
    max_tokens: int,
    max_turns: int,
    retrieval_threshold: float,
    context_window: int,
) -> QRRMainLoop:
    """
    按当前参数构建 QRR 主循环实例。

    说明：
    - 这里统一注入同一个 LLM 到 Questioner/Reflector/Optimizer，避免重复加载模型。
    """
    llm = build_langchain_llm(
        ModelLoaderConfig(
            temperature=temperature,
            max_new_tokens=max_tokens,
            context_window=context_window,
        )
    )

    memory_manager = MemoryManager()
    template_extractor = TemplateExtractor()

    shared_optimizer = PromptOptimizer(llm=llm)
    return QRRMainLoop(
        config=MainLoopConfig(
            max_turns=max_turns,
            retrieval_threshold=retrieval_threshold,
            enable_questioner_retrieval=True,
            enable_memory_save=True,
        ),
        questioner=Questioner(llm=llm),
        reflector=Reflector(llm=llm, optimizer=shared_optimizer),
        memory_manager=memory_manager,
        template_extractor=template_extractor,
    )


@st.cache_resource(show_spinner=False)
def _get_cached_loop(
    temperature: float,
    max_tokens: int,
    max_turns: int,
    retrieval_threshold: float,
    context_window: int,
) -> QRRMainLoop:
    """缓存主循环实例，避免重复加载大模型。"""
    return _build_loop(temperature, max_tokens, max_turns, retrieval_threshold, context_window)


def _render_history(history: List[Dict[str, Any]]) -> None:
    """渲染每轮演化过程。"""
    if not history:
        st.info("暂无迭代历史。")
        return

    for item in history:
        turn = item.get("turn", "?")
        st.markdown(f"#### 第 {turn} 轮演化详情")
        st.markdown("**Prompt Before**")
        st.code(item.get("prompt_before", ""))

        st.markdown("**Answer**")
        st.write(item.get("answer", ""))

        critique = item.get("critique", {})
        st.markdown("**Critique**")
        st.json(critique)

        st.markdown("**Prompt After**")
        st.code(item.get("prompt_after", ""))
        st.divider()


def _load_case_study_file() -> Dict[str, Any] | None:
    """读取 Case Study 结果文件。"""
    path = Path("/usrhome/junrong/agent-sys/outputs/case_study_results.json")
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_output_json(payload: Dict[str, Any], prefix: str) -> str:
    """保存评测结果到 outputs 目录并返回文件路径。"""
    output_dir = Path("/usrhome/junrong/agent-sys/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{prefix}_{ts}.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(output_path)


@st.cache_resource(show_spinner=False)
def _get_cached_vision_captioner_with_backend(
    vl_model_path: str,
    vl_backend: str,
    vl_base_url: str,
    vl_model_name: str,
) -> VisionCaptioner:
    """按后端参数缓存视觉描述器。"""
    return VisionCaptioner(
        config=VisionCaptionerConfig(
            model_name_or_path=vl_model_path,
            backend=vl_backend,
            vllm_base_url=vl_base_url,
            vllm_model_name=vl_model_name,
        )
    )


def _describe_uploaded_image(
    uploaded_image: Any,
    question: str,
    vl_model_path: str,
    vl_backend: str,
    vl_base_url: str,
    vl_model_name: str,
) -> str:
    """将上传图片保存到临时文件后调用 Qwen3-VL 生成描述。"""
    suffix = Path(uploaded_image.name).suffix if getattr(uploaded_image, "name", None) else ".jpg"
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix or ".jpg", delete=False) as tmp:
            tmp.write(uploaded_image.getvalue())
            tmp_path = tmp.name

        captioner = _get_cached_vision_captioner_with_backend(
            vl_model_path=vl_model_path.strip(),
            vl_backend=vl_backend.strip(),
            vl_base_url=vl_base_url.strip(),
            vl_model_name=vl_model_name.strip(),
        )
        return captioner.describe_image(image_path=tmp_path, question_hint=question)
    finally:
        if tmp_path and Path(tmp_path).exists():
            Path(tmp_path).unlink(missing_ok=True)


def _safe_list_knowledge_rows(loop: QRRMainLoop, limit: int = 300) -> List[Dict[str, Any]]:
    """
    兼容读取知识库记录。

    说明：
    - 优先调用新版 MemoryManager.list_cases。
    - 若当前是旧缓存对象（无 list_cases），回退到 collection.get 直读。
    """
    memory = getattr(loop, "memory_manager", None)
    if memory is None:
        return []

    if hasattr(memory, "list_cases"):
        rows = memory.list_cases(limit=limit)
        view_rows: List[Dict[str, Any]] = []
        for row in rows:
            meta = row.get("metadata", {})
            view_rows.append(
                {
                    "id": row.get("id", ""),
                    "question": row.get("document", ""),
                    "raw_question": meta.get("raw_question", row.get("document", "")),
                    "case_status": meta.get("case_status", "passed" if meta.get("is_pass", True) else "failed"),
                    "is_pass": bool(meta.get("is_pass", True)),
                    "question_type": meta.get("question_type", ""),
                    "domain": meta.get("domain", "通用"),
                    "abstract_pattern": meta.get("abstract_pattern", ""),
                    "evolution_turns": meta.get("evolution_turns", ""),
                    "optimized_template": meta.get("optimized_template", ""),
                    "question_template": meta.get("question_template", ""),
                    "prompt_description": meta.get("prompt_description", ""),
                    "last_answer": meta.get("last_answer", ""),
                    "graph_triples": len(meta.get("knowledge_graph_triples", [])) if isinstance(meta.get("knowledge_graph_triples"), list) else "",
                }
            )
        return view_rows

    # 旧对象兜底路径
    collection = getattr(memory, "collection", None)
    if collection is None:
        return []

    result = collection.get(limit=limit, include=["documents", "metadatas"])
    ids = result.get("ids", [])
    documents = result.get("documents", [])
    metadatas = result.get("metadatas", [])

    view_rows: List[Dict[str, Any]] = []
    for item_id, doc, meta in zip(ids, documents, metadatas):
        meta = meta or {}
        view_rows.append(
            {
                "id": item_id,
                "question": doc,
                "raw_question": meta.get("raw_question", doc),
                "case_status": meta.get("case_status", "passed" if meta.get("is_pass", True) else "failed"),
                "is_pass": bool(meta.get("is_pass", True)),
                "question_type": meta.get("question_type", ""),
                "domain": meta.get("domain", "通用"),
                "abstract_pattern": meta.get("abstract_pattern", ""),
                "evolution_turns": meta.get("evolution_turns", ""),
                "optimized_template": meta.get("optimized_template", ""),
                "question_template": meta.get("question_template", ""),
                "prompt_description": meta.get("prompt_description", ""),
                "last_answer": meta.get("last_answer", ""),
                "graph_triples": len(meta.get("knowledge_graph_triples", [])) if isinstance(meta.get("knowledge_graph_triples"), list) else "",
            }
        )
    return view_rows


def _build_knowledge_graph_dot(rows: List[Dict[str, Any]]) -> str:
    """构建三层策略知识图：抽象模式 -> 提示词 -> 优化理由。"""
    import html

    if not rows:
        return "digraph G { node [shape=box]; empty [label=\"暂无数据\"]; }"

    lines = [
        "digraph StrategyKnowledgeGraph {",
        "  rankdir=LR;",
        '  graph [fontsize=12, fontname="Arial", splines=polyline, nodesep=0.7, ranksep=1.0, pad=0.2];',
        '  node [fontname="Arial", fontsize=11, penwidth=0.8, color="#B6C2CF"];',
        '  edge [color="#7C8B9A", arrowsize=0.7, penwidth=1.0];',
    ]

    def esc_html(text: str, limit: int = 50) -> str:
        t = str(text or "").replace("\n", " ").strip()
        t = (t[:limit] + "...") if len(t) > limit else t
        return html.escape(t)

    def normalize_key(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "").strip())

    pattern_examples: Dict[str, set[str]] = {}
    template_stats: Dict[str, Dict[str, Any]] = {}
    reason_labels: Dict[str, str] = {}
    pattern_to_templates: Dict[str, set[str]] = {}
    template_to_reasons: Dict[str, set[str]] = {}

    for row in rows:
        abstract_pattern = str(row.get("abstract_pattern") or row.get("domain") or row.get("question_type") or "一般问题").strip()
        abstract_pattern = abstract_pattern.replace("领域：", "").replace("领域:", "").replace("所属领域：", "").strip()
        if not abstract_pattern:
            abstract_pattern = "一般问题"

        template_text = str(row.get("optimized_template") or "(无优化模板)").strip()
        template_key = normalize_key(template_text)
        reason_text = str(row.get("prompt_description") or "首轮答对，无需额外优化。").strip()
        reason_key = normalize_key(reason_text)
        status = str(row.get("case_status") or "passed").strip().lower()
        raw_question = str(row.get("raw_question") or row.get("question") or "").strip()

        pattern_examples.setdefault(abstract_pattern, set())
        if raw_question:
            pattern_examples[abstract_pattern].add(raw_question)

        pattern_to_templates.setdefault(abstract_pattern, set()).add(template_key)
        template_stats.setdefault(
            template_key,
            {
                "display_tpl": template_text,
                "statuses": [],
            },
        )
        template_stats[template_key]["statuses"].append(status)

        template_to_reasons.setdefault(template_key, set()).add(reason_key)
        reason_labels.setdefault(reason_key, reason_text)

    for pattern, examples_set in pattern_examples.items():
        pattern_id = f"pat_{hash(pattern) & 0xFFFFFF}"
        examples = list(examples_set)[:2]
        example_text = "<br/>".join(esc_html(item, 42) for item in examples) or "暂无样例"
        pattern_label = (
            '<<table border="0" cellborder="1" cellspacing="0" cellpadding="6" style="rounded">'
            f'<tr><td bgcolor="#E8F1FB"><b>[抽象模式]</b><br/>{esc_html(pattern, 34)}</td></tr>'
            f'<tr><td bgcolor="#F8FBFE"><font point-size="10">样例：<br/>{example_text}</font></td></tr>'
            '</table>>'
        )
        lines.append(f"  {pattern_id} [shape=none, margin=0, label={pattern_label}];")

    for template_key, template_data in template_stats.items():
        display_tpl = template_data["display_tpl"]
        passed_count = sum(1 for item in template_data["statuses"] if item == "passed")
        failed_count = sum(1 for item in template_data["statuses"] if item == "failed")
        status_badge = "通过优先" if passed_count >= failed_count else "失败续跑"
        tpl_color = "#EAF7EE" if passed_count >= failed_count else "#FFF4E8"
        tpl_border = "#7DBB91" if passed_count >= failed_count else "#E0A96D"
        tpl_id = f"tpl_{hash(template_key) & 0xFFFFFF}"
        template_label = (
            '<<table border="0" cellborder="1" cellspacing="0" cellpadding="6" style="rounded">'
            f'<tr><td bgcolor="{tpl_color}"><b>[提示词策略]</b><br/>{esc_html(display_tpl, 88)}</td></tr>'
            f'<tr><td bgcolor="#FFFFFF"><font point-size="10">状态：{esc_html(status_badge, 12)} ｜ 通过 {passed_count} / 未通过 {failed_count}</font></td></tr>'
            '</table>>'
        )
        lines.append(f'  {tpl_id} [shape=none, margin=0, color="{tpl_border}", label={template_label}];')

    for reason_key, reason_text in reason_labels.items():
        reason_id = f"rea_{hash(reason_key) & 0xFFFFFF}"
        reason_label = (
            '<<table border="0" cellborder="1" cellspacing="0" cellpadding="6" style="rounded">'
            f'<tr><td bgcolor="#FFF4F4"><b>[优化理由]</b><br/>{esc_html(reason_text, 96)}</td></tr>'
            '</table>>'
        )
        lines.append(f'  {reason_id} [shape=none, margin=0, color="#D7A3A3", label={reason_label}];')

    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(source: str, target: str, label: str, fontcolor: str) -> None:
        edge_key = (source, target, label)
        if edge_key in seen_edges:
            return
        seen_edges.add(edge_key)
        lines.append(
            f'  {source} -> {target} [label="{label}", fontcolor="{fontcolor}", fontsize=10];'
        )

    for pattern, template_keys in pattern_to_templates.items():
        pattern_id = f"pat_{hash(pattern) & 0xFFFFFF}"
        for template_key in template_keys:
            tpl_id = f"tpl_{hash(template_key) & 0xFFFFFF}"
            add_edge(pattern_id, tpl_id, "uses_template", "#5F6B76")

    for template_key, reason_keys in template_to_reasons.items():
        tpl_id = f"tpl_{hash(template_key) & 0xFFFFFF}"
        for reason_key in reason_keys:
            reason_id = f"rea_{hash(reason_key) & 0xFFFFFF}"
            add_edge(tpl_id, reason_id, "optimized_for", "#7A5A5A")

    lines.append("}")
    return "\n".join(lines)


def _build_knowledge_graph_dot_compact(rows: List[Dict[str, Any]], max_patterns: int = 12) -> str:
    """构建简洁知识图：抽象模式 -> 代表提示词（聚合视图）。"""
    if not rows:
        return "digraph G { node [shape=box]; empty [label=\"暂无数据\"]; }"

    lines = [
        "digraph StrategyKnowledgeGraphCompact {",
        "  rankdir=LR;",
        '  graph [fontsize=12, fontname="Arial", splines=true, nodesep=0.9, ranksep=1.1, pad=0.2];',
        '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11, color="#B6C2CF"];',
        '  edge [color="#6B7280", arrowsize=0.7, penwidth=1.1];',
    ]

    # pattern -> 统计与模板分布
    pattern_stats: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        pattern = str(row.get("abstract_pattern") or row.get("domain") or row.get("question_type") or "一般问题").strip()
        pattern = pattern.replace("领域：", "").replace("领域:", "").replace("所属领域：", "").strip() or "一般问题"
        template_text = str(row.get("optimized_template") or "(无优化模板)").strip()
        status = str(row.get("case_status") or "passed").strip().lower()

        if pattern not in pattern_stats:
            pattern_stats[pattern] = {
                "count": 0,
                "passed": 0,
                "failed": 0,
                "templates": Counter(),
            }

        pattern_stats[pattern]["count"] += 1
        if status == "failed":
            pattern_stats[pattern]["failed"] += 1
        else:
            pattern_stats[pattern]["passed"] += 1
        pattern_stats[pattern]["templates"][template_text] += 1

    top_patterns = sorted(
        pattern_stats.items(),
        key=lambda kv: kv[1]["count"],
        reverse=True,
    )[:max_patterns]

    def short(text: str, limit: int) -> str:
        t = re.sub(r"\s+", " ", str(text or "").strip())
        return (t[:limit] + "...") if len(t) > limit else t

    for idx, (pattern, stat) in enumerate(top_patterns, start=1):
        pat_id = f"pat_{idx}"
        pat_label = f"{short(pattern, 30)}\\n样本:{stat['count']} 通过:{stat['passed']} 失败:{stat['failed']}"
        lines.append(f'  {pat_id} [fillcolor="#EAF4FF", label="{pat_label}"];')

        # 每个 pattern 仅展示最常见的 1 个策略模板，降低图复杂度
        top_template, top_count = stat["templates"].most_common(1)[0]
        tpl_id = f"tpl_{idx}"
        tpl_label = f"{short(top_template, 42)}\\n命中:{top_count}"
        lines.append(f'  {tpl_id} [fillcolor="#EEFBEF", label="{tpl_label}"];')
        lines.append(f'  {pat_id} -> {tpl_id} [label="uses_template"];')

    lines.append("}")
    return "\n".join(lines)


def _build_knowledge_graph_dot_compact_circle(
    rows: List[Dict[str, Any]],
    max_patterns: int = 12,
) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """构建小圆节点图，并返回节点明细映射（用于下方展开详情）。"""
    if not rows:
        return 'digraph G { node [shape=circle]; empty [label=" ", xlabel="暂无数据"]; }', {}

    lines = [
        "digraph StrategyKnowledgeGraphCircle {",
        "  rankdir=LR;",
        '  graph [fontsize=12, fontname="Arial", splines=true, nodesep=0.85, ranksep=1.0, pad=0.2];',
        '  edge [color="#6B7280", arrowsize=0.7, penwidth=1.0];',
    ]

    pattern_stats: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        pattern = str(row.get("abstract_pattern") or row.get("domain") or row.get("question_type") or "一般问题").strip()
        pattern = pattern.replace("领域：", "").replace("领域:", "").replace("所属领域：", "").strip() or "一般问题"
        template_text = str(row.get("optimized_template") or "(无优化模板)").strip()
        status = str(row.get("case_status") or "passed").strip().lower()
        prompt_reason = str(row.get("prompt_description") or "").strip()

        if pattern not in pattern_stats:
            pattern_stats[pattern] = {
                "count": 0,
                "passed": 0,
                "failed": 0,
                "templates": Counter(),
                "reasons": Counter(),
            }

        pattern_stats[pattern]["count"] += 1
        if status == "failed":
            pattern_stats[pattern]["failed"] += 1
        else:
            pattern_stats[pattern]["passed"] += 1
        pattern_stats[pattern]["templates"][template_text] += 1
        if prompt_reason:
            pattern_stats[pattern]["reasons"][prompt_reason] += 1

    top_patterns = sorted(pattern_stats.items(), key=lambda kv: kv[1]["count"], reverse=True)[:max_patterns]

    def short(text: str, limit: int) -> str:
        t = re.sub(r"\s+", " ", str(text or "").strip())
        return (t[:limit] + "...") if len(t) > limit else t

    node_details: Dict[str, Dict[str, Any]] = {}

    for idx, (pattern, stat) in enumerate(top_patterns, start=1):
        pat_id = f"pat_{idx}"
        pat_color = "#DDEEFF" if stat["passed"] >= stat["failed"] else "#FFE9D6"
        pat_title = f"模式#{idx} | {pattern}"
        pat_summary = f"样本:{stat['count']} 通过:{stat['passed']} 失败:{stat['failed']}"

        lines.append(
            f'  {pat_id} [shape=circle, fixedsize=true, width=0.34, height=0.34, style="filled", fillcolor="{pat_color}", label="", xlabel="{short(pattern, 16)}"];'
        )

        top_template, top_count = stat["templates"].most_common(1)[0]
        tpl_id = f"tpl_{idx}"
        lines.append(
            f'  {tpl_id} [shape=circle, fixedsize=true, width=0.28, height=0.28, style="filled", fillcolor="#EAF7EE", label="", xlabel="{short(top_template, 18)}"];'
        )
        lines.append(f'  {pat_id} -> {tpl_id} [label="uses", fontsize=9];')

        top_reason = ""
        if stat["reasons"]:
            top_reason = stat["reasons"].most_common(1)[0][0]

        node_details[pat_id] = {
            "title": pat_title,
            "type": "pattern",
            "summary": pat_summary,
            "top_template": top_template,
            "top_template_hits": int(top_count),
            "top_reason": top_reason,
        }
        node_details[tpl_id] = {
            "title": f"模板#{idx}",
            "type": "template",
            "summary": f"命中:{top_count}",
            "template": top_template,
            "pattern": pattern,
        }

    lines.append("}")
    return "\n".join(lines), node_details


def _build_knowledge_graph_network_payload(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """构建交互网络图 payload：小圆节点 + 摘要标签 + 详情数据。"""
        if not rows:
                return {"nodes": [], "edges": [], "details": {}}

        pattern_stats: Dict[str, Dict[str, Any]] = {}
        for row in rows:
                pattern = str(row.get("abstract_pattern") or row.get("domain") or row.get("question_type") or "一般问题").strip()
                pattern = pattern.replace("领域：", "").replace("领域:", "").replace("所属领域：", "").strip() or "一般问题"
                template_text = str(row.get("optimized_template") or "(无优化模板)").strip()
                reason = str(row.get("prompt_description") or "").strip()
                status = str(row.get("case_status") or "passed").strip().lower()

                if pattern not in pattern_stats:
                        pattern_stats[pattern] = {
                                "count": 0,
                                "passed": 0,
                                "failed": 0,
                                "templates": Counter(),
                                "reasons": Counter(),
                        }

                pattern_stats[pattern]["count"] += 1
                if status == "failed":
                        pattern_stats[pattern]["failed"] += 1
                else:
                        pattern_stats[pattern]["passed"] += 1
                pattern_stats[pattern]["templates"][template_text] += 1
                if reason:
                        pattern_stats[pattern]["reasons"][reason] += 1

        # 取出所有汇聚后的模式节点，不再做截断，因为已经由全局输入记录数控制了上限
        top_patterns = sorted(pattern_stats.items(), key=lambda kv: kv[1]["count"], reverse=True)

        def short(text: str, limit: int) -> str:
                s = re.sub(r"\s+", " ", str(text or "").strip())
                return (s[:limit] + "...") if len(s) > limit else s

        nodes: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []
        details: Dict[str, Dict[str, Any]] = {}
        reason_id_map: Dict[str, str] = {}
        template_id_map: Dict[str, str] = {}

        def get_reason_id(reason_text: str) -> str:
            key = short(reason_text, 180)
            if key in reason_id_map:
                return reason_id_map[key]
            rid = f"rea_{len(reason_id_map) + 1}"
            reason_id_map[key] = rid
            nodes.append(
                {
                    "id": rid,
                    "label": short(reason_text, 20),
                    "shape": "dot",
                    "size": 11,
                    "color": "#FF9FAE",
                    "group": "reason",
                }
            )
            details[rid] = {
                "title": f"优化理由#{len(reason_id_map)}",
                "type": "reason",
                "reason": reason_text,
                "summary": "被多个模板复用时会形成汇聚节点",
            }
            return rid

        for idx, (pattern, stat) in enumerate(top_patterns, start=1):
                pat_id = f"pat_{idx}"
                pat_summary = short(pattern, 18)
                pat_color = "#6FA8FF" if stat["passed"] >= stat["failed"] else "#FFB870"

                nodes.append(
                        {
                                "id": pat_id,
                                "label": pat_summary,
                                "shape": "dot",
                                "size": 12,
                                "color": pat_color,
                                "group": "pattern",
                        }
                )

                # 每个 pattern 展示最多2个高频模板，保留一定复杂度并支持汇聚关系
                top_templates = stat["templates"].most_common(2)
                top_reason = stat["reasons"].most_common(1)[0][0] if stat["reasons"] else ""

                for t_i, (tpl_text, tpl_count) in enumerate(top_templates, start=1):
                    tpl_key = short(tpl_text, 260)
                    if tpl_key in template_id_map:
                        tpl_id = template_id_map[tpl_key]
                    else:
                        tpl_id = f"tpl_{len(template_id_map) + 1}"
                        template_id_map[tpl_key] = tpl_id
                        nodes.append(
                            {
                                "id": tpl_id,
                                "label": short(tpl_text, 20),
                                "shape": "dot",
                                "size": 10,
                                "color": "#72C28A",
                                "group": "template",
                            }
                        )
                        details[tpl_id] = {
                            "title": f"模板#{len(template_id_map)}",
                            "type": "template",
                            "template": tpl_text,
                            "summary": f"局部命中:{tpl_count}",
                            "from_pattern": pattern,
                        }

                    edges.append({"from": pat_id, "to": tpl_id, "label": "uses"})

                    # 让多个模板指向同一高频理由节点，形成“两个节点 -> 第三个节点”的汇聚关系
                    if top_reason:
                        reason_id = get_reason_id(top_reason)
                        edges.append({"from": tpl_id, "to": reason_id, "label": "optimized_for"})

                details[pat_id] = {
                        "title": f"模式#{idx}",
                        "type": "pattern",
                        "pattern": pattern,
                        "summary": f"样本:{stat['count']} | 通过:{stat['passed']} | 失败:{stat['failed']}",
                        "top_template": top_templates[0][0] if top_templates else "",
                        "top_template_hits": int(top_templates[0][1]) if top_templates else 0,
                        "top_reason": top_reason,
                }

        return {"nodes": nodes, "edges": edges, "details": details}


def _render_knowledge_graph_interactive(rows: List[Dict[str, Any]]) -> None:
        """渲染可点击知识图谱：节点小圆+摘要，点击后展开详情。"""
        payload = _build_knowledge_graph_network_payload(rows)
        if not payload["nodes"]:
                st.info("暂无可渲染的图谱数据。")
                return

        payload_json = json.dumps(payload, ensure_ascii=False)
        html = """
        <style>
            :root {
                --kg-h: clamp(420px, 70vh, 860px);
            }
            .kg-wrap {
                display: grid;
                grid-template-columns: minmax(0, 1fr) minmax(280px, 26vw);
                gap: 12px;
                align-items: start;
            }
            #kg_net {
                width: 100%;
                height: var(--kg-h);
                border: 1px solid #e5e7eb;
                border-radius: 10px;
                background: #fbfdff;
            }
            .kg-detail {
                height: var(--kg-h);
                border: 1px solid #e5e7eb;
                border-radius: 10px;
                padding: 10px;
                overflow: auto;
                background: white;
            }
            @media (max-width: 1180px) {
                .kg-wrap {
                    grid-template-columns: 1fr;
                }
                :root {
                    --kg-h: clamp(360px, 56vh, 620px);
                }
                .kg-detail {
                    height: clamp(240px, 34vh, 380px);
                }
            }
        </style>

        <div class="kg-wrap">
            <div id="kg_net"></div>
            <div class="kg-detail">
                <div style="font-weight:600;margin-bottom:8px;">节点明细</div>
                <div id="kg_detail" style="font-size:13px;color:#374151;line-height:1.5;">点击左侧任一节点查看详情</div>
            </div>
        </div>

        <script src="https://unpkg.com/vis-network@9.1.2/dist/vis-network.min.js"></script>
        <script>
            const payload = __PAYLOAD_JSON__;
            const container = document.getElementById('kg_net');
            const detail = document.getElementById('kg_detail');

            const nodes = new vis.DataSet(payload.nodes.map(n => ({
                ...n,
                font: { size: 12, color: '#1f2937', vadjust: 18 }
            })));
            const edges = new vis.DataSet(payload.edges.map(e => ({
                ...e,
                color: '#94a3b8',
                font: { size: 10, color: '#64748b', align: 'middle' },
                smooth: { type: 'dynamic' }
            })));

            const data = { nodes, edges };
            const options = {
                layout: { improvedLayout: true },
                interaction: { hover: true, dragNodes: true, multiselect: false },
                physics: {
                    enabled: true,
                    solver: 'forceAtlas2Based',
                    forceAtlas2Based: { gravitationalConstant: -40, springLength: 140, springConstant: 0.03 },
                    stabilization: { iterations: 180 }
                },
                nodes: { borderWidth: 0, shape: 'dot' },
                edges: { width: 1.1, arrows: { to: { enabled: false } } }
            };

            const network = new vis.Network(container, data, options);

            function onResize() {
                network.redraw();
            }
            window.addEventListener('resize', onResize);

            function renderDetail(nodeId) {
                const d = payload.details[nodeId];
                if (!d) {
                    detail.innerHTML = '暂无明细';
                    return;
                }
                const lines = [];
                lines.push(`<div style="font-weight:600;font-size:14px;margin-bottom:6px;">${d.title || nodeId}</div>`);
                Object.keys(d).forEach(k => {
                    if (k === 'title') return;
                    const v = (d[k] ?? '').toString();
                    lines.push(`<div><span style="color:#6b7280;">${k}:</span> ${v}</div>`);
                });
                detail.innerHTML = lines.join('');
            }

            network.on('click', function(params) {
                if (params.nodes && params.nodes.length > 0) {
                    renderDetail(params.nodes[0]);
                }
            });
        </script>
        """.replace("__PAYLOAD_JSON__", payload_json)

        components.html(html, height=980, scrolling=False)


def main() -> None:
    st.set_page_config(page_title="QRR", layout="wide")

    # 会话态：保存最近一次单问结果与批测结果
    if "single_result" not in st.session_state:
        st.session_state.single_result = None
    if "input_counter" not in st.session_state:
        st.session_state.input_counter = 0
    if "batch_results" not in st.session_state:
        st.session_state.batch_results = []
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.2
    if "max_tokens" not in st.session_state:
        st.session_state.max_tokens = 256
    if "max_turns" not in st.session_state:
        st.session_state.max_turns = 3
    if "retrieval_threshold" not in st.session_state:
        st.session_state.retrieval_threshold = 0.8
    if "context_window" not in st.session_state:
        st.session_state.context_window = 4096
    if "case_study_result" not in st.session_state:
        st.session_state.case_study_result = None
    if "compare_result" not in st.session_state:
        st.session_state.compare_result = None
    if "knowledge_rows" not in st.session_state:
        st.session_state.knowledge_rows = []
    if "mcq_eval_result" not in st.session_state:
        st.session_state.mcq_eval_result = None
    if "compare_result_path" not in st.session_state:
        st.session_state.compare_result_path = ""
    if "mcq_eval_result_path" not in st.session_state:
        st.session_state.mcq_eval_result_path = ""
    if "mcq_eval_log_path" not in st.session_state:
        st.session_state.mcq_eval_log_path = ""
    if "mcq_curve_plot_path" not in st.session_state:
        st.session_state.mcq_curve_plot_path = ""
    if "mcq_curve_plot_source" not in st.session_state:
        st.session_state.mcq_curve_plot_source = ""
    if "show_ref_input" not in st.session_state:
        st.session_state.show_ref_input = False
    if "show_image_input" not in st.session_state:
        st.session_state.show_image_input = False

    # 全局样式：侧栏 + 中央对话区（参考 Kimi 风格的简洁布局）
    st.markdown(
        """
<style>
    .stApp { background: #070b14; }
    .main .block-container {
        padding-top: 1.2rem;
        padding-left: clamp(1rem, 2.4vw, 2.4rem);
        padding-right: clamp(1rem, 2.4vw, 2.4rem);
        max-width: 100%;
    }
    .qrr-brand {
        text-align: center;
        color: #f1f5f9;
        font-size: clamp(30px, 4vw, 42px);
        font-weight: 800;
        letter-spacing: 2px;
        margin-top: 4vh;
        margin-bottom: 2vh;
    }

    [data-testid="stSidebar"] {
        width: clamp(230px, 22vw, 340px) !important;
        min-width: clamp(230px, 22vw, 340px) !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        width: 100% !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"]:has(.qrr-chat-anchor) {
        border: none !important;
        box-shadow: none !important;
        background: transparent !important;
    }

    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) {
        overflow: hidden;
    }

    .qrr-compare-box {
        overflow: hidden;
        position: relative;
        margin-top: 10px;
        padding: 10px 14px;
        background-color: #212529;
        background-image: linear-gradient(#212529, #212529), linear-gradient(to right, #3b82f6, #8b5cf6);
        background-origin: border-box;
        background-clip: padding-box, border-box;
        border: 2px solid transparent;
        border-radius: 20px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
        box-sizing: border-box;
    }

    /* Nuclear option for backgrounds */
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextArea,
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextArea * {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }
    
    /* Make sure textarea behaves properly without overflowing */
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextArea textarea {
        padding: 0 !important;
        margin: 0 !important;
        outline: none !important;
        color: #e0e0e0 !important;
        min-height: 50px;
        resize: none;
    }
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextArea label {
        display: none !important;
    }

    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextInput,
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stFileUploader {
        margin-bottom: 8px !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
    }
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextInput > div > div {
        background-color: rgba(30, 34, 40, 0.6) !important;
        border: 1px solid #3d444d !important;
        border-radius: 8px !important;
    }
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextInput input {
        color: #e0e0e0 !important;
    }

    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextArea textarea::placeholder {
        color: #6c757d !important;
    }
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextArea textarea:focus {
        border: none !important;
        box-shadow: none !important;
    }

    .qrr-compare-box .stTextArea,
    .qrr-compare-box .stTextArea * {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    .qrr-compare-box .stTextArea textarea {
        margin: 0 !important;
        padding: 0 !important;
        outline: none;
        font-size: 15px;
        color: #e0e0e0 !important;
        min-height: 52px;
        resize: none;
    }

    .qrr-compare-box .stTextArea textarea::placeholder {
        color: #6c757d !important;
    }

    .qrr-compare-box .stTextArea textarea:focus {
        border: none !important;
        box-shadow: none !important;
    }

    /* Target the buttons inside */
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stButton button {
        border-radius: 8px;
        font-size: clamp(12px, 1.25vw, 14px);
        color: #a0a0a0 !important;
        white-space: nowrap;
        background: #2b3036 !important;
        border: 1px solid #3d444d !important;
        padding: 2px 12px;
        height: 32px;
        min-height: 32px;
    }
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stButton button:hover {
        color: #ffffff !important;
        background: rgba(59, 130, 246, 0.5) !important;
        border: 1px solid rgba(59, 130, 246, 0.8) !important;
    }
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stButton p {
        font-size: 13px;
        margin: 0;
    }

    .qrr-compare-box .stButton button {
        border-radius: 8px;
        font-size: clamp(12px, 1.25vw, 14px);
        color: #a0a0a0 !important;
        white-space: nowrap;
        background: #2b3036 !important;
        border: 1px solid #3d444d !important;
        padding: 2px 12px;
        height: 32px;
        min-height: 32px;
    }

    .qrr-compare-box .stButton button:hover {
        color: #ffffff !important;
        background: rgba(59, 130, 246, 0.5) !important;
        border: 1px solid rgba(59, 130, 246, 0.8) !important;
    }

    @media (max-width: 1100px) {
        .main .block-container {
            padding-left: 0.8rem;
            padding-right: 0.8rem;
        }
        [data-testid="stSidebar"] {
            width: 240px !important;
            min-width: 240px !important;
        }
    }

    @media (max-width: 820px) {
        .main .block-container {
            padding-left: 0.5rem;
            padding-right: 0.5rem;
        }
        .qrr-brand {
            margin-top: 2vh;
            margin-bottom: 1.2vh;
            letter-spacing: 1px;
        }
    }
</style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        hints = detect_runtime_hints()
        rec = recommend_settings(hints, max_turns=st.session_state.max_turns)

        with st.expander("参数配置", expanded=False):
            st.markdown("**自动调优建议**")
            st.json(
                {
                    "cuda_available": hints.cuda_available,
                    "free_gib": round(hints.free_gib, 2),
                    "total_gib": round(hints.total_gib, 2),
                    "recommendation": {
                        "recommended_max_turns": rec.recommended_max_turns,
                        "recommended_context_window": rec.recommended_context_window,
                        "recommended_max_new_tokens": rec.recommended_max_new_tokens,
                        "recommended_gpu_memory_utilization": rec.recommended_gpu_memory_utilization,
                        "prompt_truncate_chars": rec.prompt_truncate_chars,
                        "notes": rec.notes,
                    },
                }
            )
            if st.button("应用推荐参数", use_container_width=True):
                st.session_state.max_turns = rec.recommended_max_turns
                st.session_state.context_window = rec.recommended_context_window
                st.session_state.max_tokens = rec.recommended_max_new_tokens
                st.session_state.temperature = 0.2
                st.rerun()

            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.2,
                value=float(st.session_state.temperature),
                step=0.1,
            )
            max_tokens = st.slider(
                "Max Tokens",
                min_value=64,
                max_value=2048,
                value=int(st.session_state.max_tokens),
                step=64,
            )
            max_turns = st.slider(
                "最大迭代轮次",
                min_value=1,
                max_value=8,
                value=int(st.session_state.max_turns),
                step=1,
            )
            context_window = st.slider(
                "Context Window",
                min_value=1024,
                max_value=8192,
                value=int(st.session_state.context_window),
                step=256,
            )
            retrieval_threshold = st.slider(
                "检索阈值",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.retrieval_threshold),
                step=0.05,
            )

            st.session_state.temperature = temperature
            st.session_state.max_tokens = max_tokens
            st.session_state.max_turns = max_turns
            st.session_state.context_window = context_window
            st.session_state.retrieval_threshold = retrieval_threshold

            st.caption("说明：检索先按相似度召回，再按题目意图与抽象模式做轻量重排；只有通过重排的模板才会命中。")

        temperature = float(st.session_state.temperature)
        max_tokens = int(st.session_state.max_tokens)
        max_turns = int(st.session_state.max_turns)
        context_window = int(st.session_state.context_window)
        retrieval_threshold = float(st.session_state.retrieval_threshold)

        loop = _get_cached_loop(temperature, max_tokens, max_turns, retrieval_threshold, context_window)

        st.divider()
        if "center_mode" not in st.session_state:
            st.session_state.center_mode = "ask"

        if st.button("开始会话", use_container_width=True):
            st.session_state.center_mode = "ask"
            st.rerun()
        if st.button("数据评测", use_container_width=True):
            st.session_state.center_mode = "eval"
            st.rerun()
        if st.button("模型对比", use_container_width=True):
            st.session_state.center_mode = "compare"
            st.rerun()
        if st.button("模型透视", use_container_width=True):
            st.session_state.center_mode = "case"
            st.rerun()
        if st.button("知识库", use_container_width=True):
            st.session_state.center_mode = "knowledge"
            st.rerun()

    # 中央区域：默认显示单题问答；点击“功能中心”后显示统一功能面板
    st.markdown('<div class="qrr-brand">QRR</div>', unsafe_allow_html=True)
    current_mode = st.session_state.get("center_mode", "ask")
    center_col = st.columns([0.8, 3.0, 0.8])[1]
    graph_rows_for_fullwidth = None
    graph_pattern_cap = 20
    with center_col:
        if current_mode == "ask":
            
            result = st.session_state.single_result
            if result:
                st.markdown(f"**归属领域 (Domain):** `{result.domain}`")
                st.markdown("### 最终结果")
                st.write(result.final_answer)
                with st.expander("演化过程透视", expanded=False):
                    _render_history(result.history)

            with st.container():
                st.markdown('<div class="qrr-chat-anchor"></div>', unsafe_allow_html=True)
                components.html('''
                    <script>
                    const anchor = window.parent.document.querySelector('.qrr-chat-anchor');
                    if (anchor) {
                        const vertical_container = anchor.closest('div[data-testid="stVerticalBlock"]');
                        if (vertical_container) {
                            vertical_container.setAttribute('style', 'position: fixed; bottom: 30px; padding: 10px 14px; margin-top:0; background-color: #212529; background-image: linear-gradient(#212529, #212529), linear-gradient(to right, #3b82f6, #8b5cf6); background-origin: border-box; background-clip: padding-box, border-box; border: 2px solid transparent; border-radius: 20px; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4); z-index: 10; overflow: hidden; box-sizing: border-box;');
                            
                            
                            // Manage width to act as relative to column
                            const colElement = anchor.closest('div[data-testid="column"]');
                            const updateWidth = () => {
                                if (colElement && vertical_container) {
                                    vertical_container.style.width = colElement.getBoundingClientRect().width + "px";
                                }
                            };
                            updateWidth();
                            window.addEventListener('resize', updateWidth);
                            // Also need to push the main content up so it's not hidden behind the fixed input
                            const mainContainer = window.parent.document.querySelector('.main .block-container');
                            if(mainContainer) {
                                mainContainer.style.paddingBottom = "350px";
                            }
                            
                            // Dynamically fix the textarea backgrounds
                            const allStTextAreaElements = vertical_container.querySelectorAll('.stTextArea, .stTextArea *');
                            allStTextAreaElements.forEach(el => {
                                el.style.backgroundColor = "transparent";
                                el.style.border = "none";
                                el.style.boxShadow = "none";
                            });

                            const textAreas = vertical_container.querySelectorAll('textarea');
                            textAreas.forEach(el => {
                                el.style.padding = "0";
                                el.style.margin = "0";
                                el.style.boxSizing = "border-box";
                            });
                        }
                    }
                    </script>
                ''', height=0)
                single_gt = ""
                if st.session_state.show_ref_input:
                    single_gt = st.text_input(
                        "参考答案（可选，用于辅助反思）",
                        placeholder="给出此题的标准答案，可空",
                        key=f"center_gt_input_{st.session_state.input_counter}",
                    )

                uploaded_image = None
                if st.session_state.show_image_input:
                    uploaded_image = st.file_uploader(
                        "可选：上传图片（jpg/png/webp）",
                        type=["jpg", "jpeg", "png", "webp"],
                        key=f"single_image_uploader_{st.session_state.input_counter}",
                    )
                
                question = st.text_area(
                    "",
                    placeholder="发消息...",
                    label_visibility="collapsed",
                    height=60,
                    key=f"center_question_input_{st.session_state.input_counter}",
                )
                
                def toggle_ref():
                    st.session_state.show_ref_input = not st.session_state.show_ref_input
                    
                def toggle_image():
                    st.session_state.show_image_input = not st.session_state.show_image_input

                tool_col1, tool_spacer1, tool_col2, tool_spacer2, tool_col3 = st.columns([1.6, 0.4, 1.6, 5.5, 1.2])
                with tool_col1:
                    st.button("🔗 参考答案", key="toggle_ref_btn", help="填写参考答案（可选）", on_click=toggle_ref)
                with tool_col2:
                    st.button("📷 上传图片", key="toggle_image_btn", help="上传图片（可选）", on_click=toggle_image)
                with tool_col3:
                    send_clicked = st.button("🔺 发送", key="run_single_ask_btn", use_container_width=True, help="运行单次问答")

            if send_clicked:
                if not question.strip():
                    st.warning("请输入问题后再运行。")
                else:
                    with st.spinner("Thinking..."):
                        gt_arg = single_gt.strip() if single_gt.strip() else None
                        run_kwargs: Dict[str, Any] = {
                            "question": question.strip(),
                            "ground_truth": gt_arg,
                        }

                        if uploaded_image is not None:
                            try:
                                with st.spinner():
                                    image_desc = _describe_uploaded_image(
                                        uploaded_image=uploaded_image,
                                        question=question.strip(),
                                        vl_model_path="/usrhome/junrong/agent-sys/Qwen3-VL-8B-Instruct-4bit-GPTQ",
                                        vl_backend="auto",
                                        vl_base_url="http://127.0.0.1:3001/v1",
                                        vl_model_name="Qwen3-VL-8B-Instruct-4bit-GPTQ",
                                    )
                                run_kwargs["question_type"] = "多模态问答"
                                run_kwargs["extra_context"] = f"【图片描述】\n{image_desc}"
                            except Exception as exc:
                                st.error(f"图片理解失败：{exc}")
                                st.stop()

                        st.session_state.single_result = loop.run(**run_kwargs)
                        st.session_state.input_counter += 1
                        st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        elif current_mode in {"eval", "compare", "case", "knowledge"}:
            st.markdown('<div class="qrr-card">', unsafe_allow_html=True)
            if current_mode == "eval":
                st.subheader("数据评测")
                st.caption("在一个模块中完成两类评测：无标签批量问答、带标签准确率评测。")
                st.markdown(
                    """
**数据格式要求**

1. `批量问答（无标签）`
   - 文件类型：`jsonl`
   - 每行可为：
     - JSON 对象，至少包含 `question` / `input` / `query` / `prompt` / `text` 之一
     - 或者一行纯文本问题

2. `准确率评测（有标签）`
   - `CommonsenseQA`：`jsonl`，需包含 `question.stem`、`question.choices[]`、`answerKey`
   - `StrategyQA`：`json` 或 `jsonl`，需包含 `question`、`answer`（可解析为 true/false）
                    """
                )

                eval_mode = st.radio(
                    "选择评测模式",
                    ["批量问答（无标签）", "准确率评测（有标签）"],
                    key="dataset_eval_mode",
                )

                if eval_mode == "批量问答（无标签）":
                    uploaded_file = st.file_uploader(
                        "上传问题文件（jsonl）",
                        type=["jsonl"],
                        key="batch_uploader_unified",
                    )
                    if st.button("开始批量跑测", use_container_width=True, key="run_batch_unified"):
                        if uploaded_file is None:
                            st.warning("请先上传 jsonl 文件。")
                        else:
                            questions = _parse_jsonl_questions(uploaded_file.getvalue())
                            if not questions:
                                st.warning("未解析到有效问题，请检查 JSONL 字段（question/input/query/text）。")
                            else:
                                batch_results: List[Dict[str, Any]] = []
                                progress = st.progress(0.0)
                                for idx, q in enumerate(questions, start=1):
                                    result = loop.run(question=q)
                                    batch_results.append(
                                        {
                                            "index": idx,
                                            "question": q,
                                            "is_pass": result.is_pass,
                                            "total_turns": result.total_turns,
                                            "final_answer": result.final_answer,
                                        }
                                    )
                                    progress.progress(idx / len(questions))

                                st.session_state.batch_results = batch_results
                                st.success(f"批量跑测完成，共 {len(batch_results)} 条。")

                    if st.session_state.batch_results:
                        st.markdown("#### 批量测试结果")
                        st.dataframe(st.session_state.batch_results, use_container_width=True)

                else:
                    eval_dataset_type = st.selectbox(
                        "选择数据集类别",
                        ["CommonsenseQA", "StrategyQA"],
                        key="eval_dataset_type",
                    )
                    uploaded_eval_file = st.file_uploader(
                        f"上传 {eval_dataset_type} 文件 ({'jsonl' if eval_dataset_type=='CommonsenseQA' else 'json/jsonl'})",
                        type=["jsonl", "json"],
                        key="eval_uploader",
                    )
                    eval_count = st.slider(
                        "评测样本数（不是迭代轮次）",
                        min_value=10,
                        max_value=500,
                        value=50,
                        step=10,
                        key="eval_count_unified",
                    )
                    resume_col, fresh_col = st.columns(2)

                    with fresh_col:
                        run_fresh = st.button("运行 Baseline vs QRR 评测", use_container_width=True, key="run_eval_fresh_unified")
                    with resume_col:
                        run_resume = st.button("从断点继续评测", use_container_width=True, key="run_eval_resume_unified")

                    if run_fresh or run_resume:
                        if uploaded_eval_file is None:
                            st.warning(f"请先上传 {eval_dataset_type} 数据集文件。")
                        else:
                            if eval_dataset_type == "StrategyQA":
                                rows = _parse_strategyqa(uploaded_eval_file.getvalue())
                            else:
                                rows = _parse_commonsenseqa(uploaded_eval_file.getvalue())

                            if not rows:
                                st.warning(f"未解析到有效样本，请确认文件属于 {eval_dataset_type} 格式。")
                            else:
                                samples = rows[: min(eval_count, len(rows))]
                                partial_state = None

                                if run_resume:
                                    existing_log = st.session_state.mcq_eval_log_path
                                    if existing_log:
                                        candidate_partial = str(Path(existing_log).with_suffix(".partial.json"))
                                        partial_state = load_partial_state(candidate_partial)
                                    if not partial_state:
                                        st.warning("未找到可用断点快照，请先运行一次评测。")
                                        partial_state = None
                                    else:
                                        partial_total = int(partial_state.get("total", 0))
                                        if partial_total != len(samples):
                                            st.warning("断点快照与当前样本数不一致，已改为全新评测。")
                                            partial_state = None

                                if partial_state:
                                    log_path = partial_state.get("log_path", st.session_state.mcq_eval_log_path)
                                else:
                                    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                                    log_prefix = "strategyqa_eval" if eval_dataset_type == "StrategyQA" else "csqa_eval"
                                    log_path = f"/usrhome/junrong/agent-sys/outputs/{log_prefix}_{run_ts}.log"

                                st.session_state.mcq_eval_log_path = log_path
                                result_payload = _run_eval_with_live_updates(
                                    loop=loop,
                                    samples=samples,
                                    max_turns=max_turns,
                                    log_path=log_path,
                                    dataset_type=eval_dataset_type,
                                    initial_state=partial_state,
                                )
                                st.session_state.mcq_eval_result = result_payload
                                save_prefix = "strategyqa" if eval_dataset_type == "StrategyQA" else "csqa_eval"
                                st.session_state.mcq_eval_result_path = _save_output_json(
                                    result_payload,
                                    prefix=save_prefix,
                                )

                    eval_result = st.session_state.mcq_eval_result
                    if eval_result:
                        st.markdown("#### 评测结果")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("样本数", int(eval_result["total"]))
                        c2.metric("Baseline 准确率", f"{eval_result['baseline_acc'] * 100:.2f}%")
                        c3.metric("QRR 准确率", f"{eval_result.get('qrr_acc', 0.0) * 100:.2f}%")
                        c4.metric("QRR 严格准确率", f"{eval_result.get('qrr_strict_acc', 0.0) * 100:.2f}%")
                        st.caption(
                            f"Baseline 严格准确率: {eval_result.get('baseline_strict_acc', 0.0) * 100:.2f}% ｜ "
                            f"Baseline 严格输出率: {eval_result.get('baseline_strict_valid_rate', 0.0) * 100:.2f}% ｜ "
                            f"QRR 严格输出率: {eval_result.get('qrr_strict_valid_rate', 0.0) * 100:.2f}% ｜ "
                            f"QRR 反思通过率: {eval_result.get('qrr_pass_rate', 0.0) * 100:.2f}%"
                        )
                        if eval_result.get("switched_to_cpu"):
                            st.warning("评测过程中检测到致命 CUDA 错误，已自动切换到 CPU 继续执行。")
                        st.dataframe(eval_result["details"], use_container_width=True)
                        if st.session_state.mcq_eval_result_path:
                            st.caption(f"评测结果已保存：{st.session_state.mcq_eval_result_path}")
                        if st.session_state.mcq_eval_log_path:
                            st.caption(f"评测日志已保存：{st.session_state.mcq_eval_log_path}")
                        if eval_result.get("partial_path"):
                            st.caption(f"评测进度快照：{eval_result.get('partial_path')}")
                        st.caption(
                            f"本次进度：已开始 {eval_result.get('started', 0)}/{eval_result.get('total', 0)} ｜ "
                            f"已完成 {eval_result.get('processed', 0)}/{eval_result.get('total', 0)}"
                        )
                        if eval_result.get("interrupted"):
                            st.warning(
                                "评测出现中断："
                                f"{eval_result.get('interruption_reason', '未知原因')} | "
                                f"已完成 {eval_result.get('processed', 0)}/{eval_result.get('total', 0)}"
                            )
                        if eval_result.get("log_tail"):
                            with st.expander("最近评测日志（落盘同步）", expanded=False):
                                st.code("\n".join(eval_result.get("log_tail", [])), language="text")

                        chunk_rows = _build_chunk_accuracy_rows(
                            eval_result.get("details", []),
                            chunk_size=100,
                        )
                        if chunk_rows:
                            st.markdown("#### 每100题准确率曲线")
                            st.caption("按题号区间统计 Baseline 与 QRR 的分段准确率。")
                            chart_rows = [
                                {
                                    "区间": row["区间"],
                                    "Baseline准确率": row["Baseline准确率"],
                                    "QRR准确率": row["QRR准确率"],
                                }
                                for row in chunk_rows
                            ]
                            st.line_chart(chart_rows, x="区间", y=["Baseline准确率", "QRR准确率"])
                            st.dataframe(chunk_rows, use_container_width=True)

                            dataset_name = str(eval_result.get("dataset", st.session_state.get("eval_dataset_type", "CommonsenseQA")))
                            eval_source = st.session_state.mcq_eval_result_path or (
                                f"{eval_result.get('timestamp', '')}_{eval_result.get('total', '')}"
                            )
                            if st.session_state.mcq_curve_plot_source != eval_source:
                                try:
                                    st.session_state.mcq_curve_plot_path = _save_chunk_accuracy_curve_png(
                                        chunk_rows=chunk_rows,
                                        dataset_name=dataset_name,
                                    )
                                    st.session_state.mcq_curve_plot_source = eval_source
                                except Exception as exc:
                                    st.warning(f"曲线图保存失败：{exc}")

                            if st.session_state.mcq_curve_plot_path:
                                st.caption(f"分段准确率曲线已保存：{st.session_state.mcq_curve_plot_path}")

            elif current_mode == "compare":
                st.subheader("模型对比")
                with st.container():
                    st.markdown('<div class="qrr-compare-anchor"></div>', unsafe_allow_html=True)
                    components.html('''
                        <script>
                        const anchor = window.parent.document.querySelector('.qrr-compare-anchor');
                        if (anchor) {
                            const compareBox = anchor.closest('div[data-testid="stVerticalBlock"]');
                            if (compareBox) {
                                compareBox.classList.add('qrr-compare-box');

                                const allStTextAreaElements = compareBox.querySelectorAll('.stTextArea, .stTextArea *');
                                allStTextAreaElements.forEach(el => {
                                    el.style.backgroundColor = "transparent";
                                    el.style.border = "none";
                                    el.style.boxShadow = "none";
                                });

                                const textAreas = compareBox.querySelectorAll('textarea');
                                textAreas.forEach(el => {
                                    el.style.padding = "0";
                                    el.style.margin = "0";
                                    el.style.boxSizing = "border-box";
                                });
                            }
                            anchor.style.display = 'none';
                        }
                        </script>
                    ''', height=0)
                    compare_question = st.text_area(
                        "",
                        height=66,
                        placeholder="例如：地面湿了是否必然下雨？请区分必要条件与充分条件并给反例。",
                        key="compare_question_input",
                        label_visibility="collapsed",
                    )
                    cmp_spacer, cmp_run_col = st.columns([8.4, 1.6])
                    with cmp_run_col:
                        run_compare_clicked = st.button("🔺 对比", key="run_compare_btn", use_container_width=True)

                if run_compare_clicked:
                    if not compare_question.strip():
                        st.warning("请输入对比问题后再运行。")
                    else:
                        with st.spinner("正在执行 Baseline vs QRR 对比 ..."):
                            shared_llm = loop.questioner.llm
                            compare_result = compare_one_question(
                                llm=shared_llm,
                                question=compare_question.strip(),
                                max_turns=max_turns,
                            )
                            st.session_state.compare_result = compare_result
                            save_payload = {
                                "timestamp": datetime.now().isoformat(timespec="seconds"),
                                "max_turns": max_turns,
                                "record": compare_result,
                            }
                            st.session_state.compare_result_path = _save_output_json(
                                save_payload,
                                prefix="baseline_vs_qrr",
                            )

                compare_result = st.session_state.compare_result
                if compare_result:
                    qrr_record = compare_result.get("qrr", {})
                    left_ans, right_ans = st.columns(2)
                    with left_ans:
                        st.markdown("**Baseline（原始模型）**")
                        st.write(compare_result["baseline"]["answer"])
                        st.json(compare_result["baseline"]["quality_flags"])
                    with right_ans:
                        st.markdown("**QRR（检索推理反思系统）**")
                        st.write(qrr_record.get("answer", ""))
                        st.json(qrr_record.get("quality_flags", {}))
                        st.caption(
                            f"总轮次: {qrr_record.get('total_turns', 0)} | "
                            f"是否通过: {qrr_record.get('is_pass', False)}"
                        )
                    if st.session_state.compare_result_path:
                        st.caption(f"对比结果已保存：{st.session_state.compare_result_path}")

            elif current_mode == "case":
                st.subheader("模型透视")
                case_col1, case_col2 = st.columns(2)
                with case_col1:
                    if st.button("运行 Case Study（Dry Run）", use_container_width=True):
                        with st.spinner("正在执行 Case Study dry-run ..."):
                            st.session_state.case_study_result = run_case_study(dry_run=True, max_turns=2)
                with case_col2:
                    if st.button("加载结果文件", use_container_width=True):
                        loaded = _load_case_study_file()
                        if loaded is None:
                            st.warning("未找到结果文件：outputs/case_study_results.json")
                        else:
                            st.session_state.case_study_result = loaded

                case_result = st.session_state.case_study_result
                if case_result:
                    total_cases = int(case_result.get("total_cases", 0))
                    pass_count = int(case_result.get("pass_count", 0))
                    pass_rate = float(case_result.get("pass_rate", 0.0))

                    m1, m2, m3 = st.columns(3)
                    m1.metric("总样例数", total_cases)
                    m2.metric("通过数", pass_count)
                    m3.metric("通过率", f"{pass_rate * 100:.2f}%")

                    records = case_result.get("records", [])
                    if records:
                        st.dataframe(records, use_container_width=True)

            elif current_mode == "knowledge":
                st.subheader("知识库")
                k_col1, k_col2 = st.columns(2)
                with k_col1:
                    if st.button("加载知识库记录", use_container_width=True):
                        st.session_state.knowledge_rows = _safe_list_knowledge_rows(loop, limit=300)
                with k_col2:
                    if st.button("清空本地显示", use_container_width=True):
                        st.session_state.knowledge_rows = []

                if st.session_state.knowledge_rows:
                    st.dataframe(st.session_state.knowledge_rows, use_container_width=True)
                    st.markdown("#### 知识图谱视图")
                    total_rows = len(st.session_state.knowledge_rows)

                    if total_rows > 1:
                        default_limit = min(80, total_rows)
                        graph_limit = st.slider(
                            "图谱渲染记录数（⚠️ 节点过多可能导致图谱杂乱或浏览器卡顿）",
                            min_value=1,
                            max_value=total_rows,
                            value=default_limit,
                        )
                    else:
                        graph_limit = total_rows

                    graph_rows_for_fullwidth = st.session_state.knowledge_rows[:graph_limit]
                    st.caption("知识图谱展示在页面下方全宽区域。")
                else:
                    st.info("点击“加载知识库记录”查看已沉淀的历史案例。")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("请从左侧选择一个功能入口。")

    if current_mode == "knowledge" and graph_rows_for_fullwidth:
        st.markdown("#### 知识图谱（全宽）")
        _render_knowledge_graph_interactive(
            graph_rows_for_fullwidth
        )


if __name__ == "__main__":
    main()