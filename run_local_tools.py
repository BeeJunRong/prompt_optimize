from __future__ import annotations
from format_utils import to_chatml

import argparse
import json
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from compare_baseline_vs_qrr import compare_one_question
from eval_shared import build_chunk_accuracy_core, save_chunk_accuracy_curve_png
from eval_runtime_shared import append_eval_log, load_partial_state, write_partial_state
from eval_executor_shared import run_eval_sample
from main_loop import QRRMainLoop, MainLoopConfig, QRRResult
from memory_manager import MemoryManager
from model_loader import ModelLoaderConfig, build_langchain_llm
from optimizer import PromptOptimizer
from questioner import Questioner
from reflector import Reflector
from run_case_study import run_case_study
from vision_captioner import VisionCaptioner, VisionCaptionerConfig

try:
    import resource
except Exception:  # pragma: no cover
    resource = None


def _reset_cuda_peak_memory_stats() -> None:
    try:
        import torch

        if not torch.cuda.is_available():
            return
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.reset_peak_memory_stats(i)
    except Exception:
        return


def _get_peak_cuda_memory_gib() -> float:
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0
        peak_bytes = 0
        for i in range(torch.cuda.device_count()):
            peak_bytes = max(peak_bytes, int(torch.cuda.max_memory_allocated(i)))
        return peak_bytes / (1024**3)
    except Exception:
        return 0.0


def _get_peak_rss_gib() -> float:
    if resource is None:
        return 0.0
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # Linux 下 ru_maxrss 单位是 KiB。
        return float(usage.ru_maxrss) / (1024**2)
    except Exception:
        return 0.0


def _safe_get_question(item: Dict[str, Any]) -> str:
    for key in ["question", "input", "query", "prompt", "text"]:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _parse_jsonl_questions(path: str) -> List[str]:
    questions: List[str] = []
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                q = _safe_get_question(obj)
                if q:
                    questions.append(q)
            elif isinstance(obj, str) and obj.strip():
                questions.append(obj.strip())
        except json.JSONDecodeError:
            questions.append(line)
    return questions


def _parse_commonsenseqa(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        answer_key = str(obj.get("answerKey", "")).strip()
        q = obj.get("question", {})
        stem = str(q.get("stem", "")).strip()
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
                    "answerKey": answer_key.upper(),
                }
            )
    return rows


def _looks_like_csqa_without_answer_key(path: str, probe_lines: int = 200) -> bool:
    """检测文件是否像 CommonsenseQA 但缺少 answerKey（常见于官方 test split）。"""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    checked = 0
    matched_unlabeled = 0
    for line in text.splitlines():
        if checked >= probe_lines:
            break
        line = line.strip()
        if not line:
            continue
        checked += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        q = obj.get("question", {})
        stem = str(q.get("stem", "")).strip() if isinstance(q, dict) else ""
        choices = q.get("choices", []) if isinstance(q, dict) else []
        has_answer = bool(str(obj.get("answerKey", "")).strip())
        if stem and isinstance(choices, list) and choices and not has_answer:
            matched_unlabeled += 1

    return matched_unlabeled > 0


def _parse_strategyqa(path: str) -> List[Dict[str, Any]]:
    """解析 StrategyQA JSON（数组）或 JSONL，统一为二分类 A/B 结构。"""
    rows: List[Dict[str, Any]] = []
    text = Path(path).read_text(encoding="utf-8", errors="ignore")

    raw_items: List[Any] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            raw_items = parsed
        elif isinstance(parsed, dict):
            raw_items = [parsed]
    except json.JSONDecodeError:
        # 兼容 JSONL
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

        rows.append(
            {
                "id": str(obj.get("qid", obj.get("id", ""))).strip(),
                "question": question,
                "choices": [
                    {"label": "A", "text": "yes"},
                    {"label": "B", "text": "no"},
                ],
                "answerKey": answer_key,
            }
        )

    return rows


def _build_mcq_prompt(stem: str, choices: List[Dict[str, str]]) -> str:
    choice_lines = [f"{item['label']}. {item['text']}" for item in choices]
    return (
        "你是常识推理答题助手。请从给定选项中选出唯一最合理答案。\n"
        "只输出一个大写字母（A/B/C/D/E），不要输出其他文字。\n\n"
        f"题目：{stem}\n"
        "选项：\n"
        + "\n".join(choice_lines)
    )


def _build_mcq_content(stem: str, choices: List[Dict[str, str]]) -> str:
    """构建供 QRR 使用的题干内容（不含额外回答指令，避免提示词套娃）。"""
    choice_lines = [f"{item['label']}. {item['text']}" for item in choices]
    return f"题目：{stem}\n选项：\n" + "\n".join(choice_lines)


def _build_strategyqa_prompt(question: str) -> str:
    return (
        "你是常识判断助手。请根据问题判断真伪。\n"
        "只输出一个大写字母（A/B），不要输出其他文字。\n\n"
        f"题目：{question}\n"
        "选项：\n"
        "A. yes\n"
        "B. no"
    )


def _build_strategyqa_content(question: str) -> str:
    """构建供 QRR 使用的 StrategyQA 内容（不含额外回答指令）。"""
    return f"题目：{question}\n选项：\nA. yes\nB. no"


def _extract_choice_label_strict(answer: str) -> str:
    return _extract_choice_label_strict_with_labels(answer, ["A", "B", "C", "D", "E"])


def _extract_choice_label_strict_with_labels(answer: str, labels: List[str]) -> str:
    label_set = "".join(sorted({x.strip().upper() for x in labels if x and x.strip()}))
    if not label_set:
        return ""
    m = re.match(rf"^\s*([{re.escape(label_set)}])\s*$", (answer or "").upper())
    return m.group(1) if m else ""


def _extract_choice_label(answer: str, choices: List[Dict[str, str]]) -> str:
    valid_labels = [item.get("label", "").strip().upper() for item in choices if item.get("label")]
    valid_set = "".join(sorted(set(valid_labels))) or "ABCDE"

    raw = (answer or "")
    text = raw.strip().upper()

    # 1) 严格匹配：仅一个字母
    strict = _extract_choice_label_strict_with_labels(text, list(valid_set))
    if strict:
        return strict

    # 2) 显式答案标记优先（中英文，兼容 FINAL_ANSWER）
    tagged = re.search(
        rf"(?:答案|ANSWER|FINAL[_ ]?ANSWER|结论|最终答案)\s*[:：]?\s*([{re.escape(valid_set)}])\b",
        text,
    )
    if tagged:
        return tagged.group(1)

    # 3) 退化策略：仅在“最后一行很短”或明确括号包裹时提取，避免句首英文 A 误判。
    lines = [ln.strip().upper() for ln in raw.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        if len(last_line) <= 8:
            m_short = re.search(rf"([{re.escape(valid_set)}])", last_line)
            if m_short:
                return m_short.group(1)
    wrapped = re.search(rf"[<\(\[]\s*([{re.escape(valid_set)}])\s*[>\)\]]", text)
    if wrapped:
        return wrapped.group(1)

    low = raw.lower()
    for item in choices:
        if item["text"].lower() in low:
            return item["label"].upper()
    return ""


def _llm_output_to_text(output: Any) -> str:
    """兼容 AIMessage/字符串等不同返回类型，统一抽取文本内容。"""
    content = getattr(output, "content", None)
    if isinstance(content, str):
        return content.strip()
    return str(output or "").strip()


def _clip_text(text: Any, max_chars: int = 500) -> str:
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + " ...[truncated]"


def _build_chunk_accuracy_rows(details: List[Dict[str, Any]], chunk_size: int = 100) -> List[Dict[str, Any]]:
    """按分段统计 Baseline/QRR 准确率，默认每 100 题一段。"""
    return build_chunk_accuracy_core(details=details, chunk_size=chunk_size)


def _save_chunk_accuracy_curve_png(
    chunk_rows: List[Dict[str, Any]],
    output_dir: Path,
    output_prefix: str,
    dataset_name: str,
    ts: str,
) -> Path:
    """保存分段准确率曲线图到 outputs 目录。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    img_path = output_dir / f"{output_prefix}_{dataset_name}_chunk_acc_{ts}.png"
    save_chunk_accuracy_curve_png(
        rows=chunk_rows,
        output_path=img_path,
        dataset_name=dataset_name,
        range_key="range",
        baseline_key="baseline_acc",
        qrr_key="qrr_acc",
    )
    return img_path


def _run_with_timeout(func: Any, timeout_sec: int) -> Any:
    with ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(func)
        return future.result(timeout=timeout_sec)


def _is_fatal_cuda_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    keys = [
        "device-side assert triggered",
        "cuda error",
        "probability tensor contains either",
        "nan",
        "inf",
    ]
    return any(k in msg for k in keys)


def _append_log(log_path: Path, msg: str) -> None:
    append_eval_log(log_path, msg, with_timestamp=True)


class LocalCSQAEvaluator:
    def __init__(
        self,
        model_cfg: ModelLoaderConfig,
        max_turns: int,
        timeout_sec: int = 150,
        enable_questioner_retrieval: bool = True,
        enable_memory_save: bool = True,
        enable_graph_build: bool = True,
    ):
        self.model_cfg = model_cfg
        self.max_turns = max_turns
        self.timeout_sec = timeout_sec
        self.enable_questioner_retrieval = enable_questioner_retrieval
        self.enable_memory_save = enable_memory_save
        self.enable_graph_build = enable_graph_build
        self.switched_to_cpu = False
        self.eval_llm, self.eval_loop = self._build_runtime(force_cpu=False)

    def _build_runtime(self, force_cpu: bool) -> Tuple[Any, QRRMainLoop]:
        if force_cpu:
            base_llm = build_langchain_llm(
                ModelLoaderConfig(
                    model_name_or_path=self.model_cfg.model_name_or_path,
                    max_new_tokens=512,
                    temperature=0.0,
                    top_p=1.0,
                    repetition_penalty=1.0,
                    context_window=2048,
                    use_4bit=False,
                    force_cpu=True,
                )
            )
            # baseline 评测保持短输出，减少格式污染
            eval_llm = base_llm.bind(
                pipeline_kwargs={
                    "max_new_tokens": 512,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                    "repetition_penalty": 1.0,
                }
            )
            # QRR 反思/优化链路需要更长输出预算，避免反馈被截断
            qrr_llm = base_llm.bind(
                pipeline_kwargs={
                    "max_new_tokens": 512,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                    "repetition_penalty": 1.0,
                }
            )
        else:
            base_llm = build_langchain_llm(
                ModelLoaderConfig(
                    model_name_or_path=self.model_cfg.model_name_or_path,
                    max_new_tokens=512,
                    temperature=0.0,
                    top_p=1.0,
                    repetition_penalty=1.0,
                    context_window=2048,
                    use_4bit=True,
                )
            )
            eval_llm = base_llm.bind(
                pipeline_kwargs={
                    "max_new_tokens": 512,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                    "repetition_penalty": 1.0,
                }
            )
            qrr_llm = base_llm.bind(
                pipeline_kwargs={
                    "max_new_tokens": 512,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                    "repetition_penalty": 1.0,
                }
            )

        from memory_manager import MemoryManager, MemoryManagerConfig
        from template_extractor import TemplateExtractor
        memory_manager = None
        template_extractor = None
        if self.enable_questioner_retrieval or self.enable_memory_save:
            memory_manager = MemoryManager(config=MemoryManagerConfig())
        if self.enable_memory_save:
            template_extractor = TemplateExtractor()

        qrr_optimizer = PromptOptimizer(llm=qrr_llm)
        eval_loop = QRRMainLoop(
            config=MainLoopConfig(
                max_turns=self.max_turns,
                enable_questioner_retrieval=self.enable_questioner_retrieval,
                enable_memory_save=self.enable_memory_save,
                enable_graph_build=self.enable_graph_build,
            ),
            questioner=Questioner(llm=qrr_llm),
            reflector=Reflector(llm=qrr_llm, optimizer=qrr_optimizer),
            memory_manager=memory_manager,
            template_extractor=template_extractor,
        )
        return eval_llm, eval_loop

    def fallback_cpu(self) -> None:
        if self.switched_to_cpu:
            return
        self.eval_llm, self.eval_loop = self._build_runtime(force_cpu=True)
        self.switched_to_cpu = True


def _save_json(payload: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_csqa_eval_cli(
    input_jsonl: str,
    eval_count: int,
    max_turns: int,
    output_prefix: str,
    resume_from: str,
    enable_questioner_retrieval: bool = True,
    enable_memory_save: bool = True,
    enable_graph_build: bool = True,
) -> Path:
    rows = _parse_commonsenseqa(input_jsonl)
    samples = rows[: min(eval_count, len(rows))]
    if not samples:
        if _looks_like_csqa_without_answer_key(input_jsonl):
            raise ValueError(
                "检测到输入文件像 CommonsenseQA test 集，但缺少 answerKey 标签。"
                "当前 csqa-eval 需要有标签才能计算准确率。"
                "请改用 commonsenseqa/dev.jsonl 或 train.jsonl。"
            )
        raise ValueError("未解析到有效 CommonsenseQA 样本。")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("/usrhome/junrong/agent-sys/outputs")
    if resume_from:
        partial_path = Path(resume_from)
        if not partial_path.exists():
            raise FileNotFoundError(f"断点文件不存在: {partial_path}")
        state = load_partial_state(partial_path)
        if state is None:
            raise ValueError(f"断点文件无法解析: {partial_path}")
        log_path = Path(state.get("log_path", str(output_dir / f"{output_prefix}_{ts}.log")))
        base = state
    else:
        log_path = output_dir / f"{output_prefix}_{ts}.log"
        base = {}

    partial_path = log_path.with_suffix(".partial.json")
    json_out = output_dir / f"{output_prefix}_{ts}.json"

    evaluator = LocalCSQAEvaluator(
        model_cfg=ModelLoaderConfig(),
        max_turns=max_turns,
        enable_questioner_retrieval=enable_questioner_retrieval,
        enable_memory_save=enable_memory_save,
        enable_graph_build=enable_graph_build,
    )

    total = len(samples)
    eval_started_at = time.perf_counter()
    _reset_cuda_peak_memory_stats()
    started = int(base.get("started", 0))
    processed = int(base.get("processed", 0))
    errors = int(base.get("errors", 0))
    baseline_correct = int(base.get("baseline_correct", 0))
    qrr_correct = int(base.get("qrr_correct", base.get("atr_correct", 0)))
    qrr_pass_count = int(base.get("qrr_pass_count", base.get("atr_pass_count", 0)))
    baseline_total_sec = float(base.get("baseline_total_sec", 0.0))
    qrr_total_sec = float(base.get("qrr_total_sec", 0.0))
    sample_total_sec = float(base.get("sample_total_sec", 0.0))
    details: List[Dict[str, Any]] = list(base.get("details", []))

    def flush_partial() -> None:
        write_partial_state(
            partial_path,
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "started": started,
                "processed": processed,
                "total": total,
                "errors": errors,
                "baseline_correct": baseline_correct,
                "qrr_correct": qrr_correct,
                "qrr_pass_count": qrr_pass_count,
                "baseline_total_sec": baseline_total_sec,
                "qrr_total_sec": qrr_total_sec,
                "sample_total_sec": sample_total_sec,
                "details": details,
                "log_path": str(log_path),
            },
        )

    _append_log(
        log_path,
        (
            f"评测开始 total={total}, max_turns={max_turns}, resume={bool(resume_from)}, "
            f"retrieval={enable_questioner_retrieval}, memory_save={enable_memory_save}, graph_build={enable_graph_build}"
        ),
    )

    for idx in range(processed + 1, total + 1):
        started = idx
        item = samples[idx - 1]
        qrr_question = _build_mcq_content(item["stem"], item["choices"])
        
        # generate the EXACT prompt that questioner.py will use for the first run
        from questioner import QuestionerConfig
        base_p = QuestionerConfig().base_prompt
        # For csqa
        mcq_prompt = (
            f"{base_p}\n\n"
            "你正在回答常识选择题。请结合日常常识推理。提示：1) 识别题目核心实体与选项间的直接关系（如用途、地点、因果等）；2) 排除荒谬或强行关联的选项；3) 优先选择最符合日常直觉的答案，避免过度发散。\n"
            "输出要求：\n"
            "1) 简要写出推理过程（1-2句即可，直指核心原因）；\n"
            f"2) 最后一行必须单独写：FINAL_ANSWER: <A/B/C/D/E>；\n"
            "3) FINAL_ANSWER 只能有一个选项字母；\n"
            "4) 即使不确定，也要给出最可能的唯一选项。\n\n"
            f"题目与选项：\n{qrr_question.strip()}"
        )
        # Use exact prompt for baseline
        from format_utils import to_chatml
        prompt = mcq_prompt

        gt = item["answerKey"]
        _append_log(log_path, f"开始样本 {idx}/{total}, id={item.get('id', '')}, gt={gt}")

        baseline_llm = evaluator.eval_llm.bind(
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            do_sample=False,
        )
        eval_res = run_eval_sample(
            prompt=prompt,
            qrr_question=qrr_question,
            choices=item["choices"],
            gt=gt,
            dataset_type="CommonsenseQA",
            timeout_sec=evaluator.timeout_sec,
            run_with_timeout=_run_with_timeout,
            baseline_infer=lambda p: baseline_llm.invoke(to_chatml(p)),
            qrr_infer=lambda q, d, g: evaluator.eval_loop.run(question=q, question_type=d, ground_truth=g),
            llm_output_to_text=_llm_output_to_text,
            extract_choice_label=_extract_choice_label,
        )

        qrr_result = eval_res.get("qrr_result")
        baseline_sec = float(eval_res.get("baseline_sec", 0.0) or 0.0)
        qrr_sec = float(eval_res.get("qrr_sec", 0.0) or 0.0)
        sample_sec = float(eval_res.get("sample_sec", 0.0) or 0.0)
        baseline_total_sec += baseline_sec
        qrr_total_sec += qrr_sec
        sample_total_sec += sample_sec
        baseline_answer = str(eval_res.get("baseline_answer", ""))
        baseline_pred = str(eval_res.get("baseline_pred", ""))
        baseline_hit = bool(eval_res.get("baseline_hit", False))
        qrr_answer = str(eval_res.get("qrr_answer", ""))
        qrr_pred = str(eval_res.get("qrr_pred", ""))
        qrr_hit = bool(eval_res.get("qrr_hit", False))
        qrr_pass = bool(eval_res.get("qrr_is_pass", False))

        if baseline_hit:
            baseline_correct += 1
        if qrr_hit:
            qrr_correct += 1
        if qrr_pass:
            qrr_pass_count += 1

        if eval_res.get("status") == "ok":
            qrr_status = "ok"
            _append_log(
                log_path,
                (
                    f"样本完成 {idx}/{total}: baseline_pred={baseline_pred or '-'} "
                    f"qrr_pred={qrr_pred or '-'} baseline_hit={baseline_hit} qrr_hit={qrr_hit}"
                ),
            )
        else:
            errors += 1
            exc = eval_res.get("exception")
            if isinstance(exc, Exception) and _is_fatal_cuda_error(exc) and not evaluator.switched_to_cpu:
                _append_log(log_path, "检测到致命 CUDA 错误，尝试切换 CPU...")
                try:
                    evaluator.fallback_cpu()
                    _append_log(log_path, "已切换到 CPU 模式。")
                except Exception as switch_exc:
                    _append_log(log_path, f"CPU 回退失败: {switch_exc}")

            if isinstance(exc, FuturesTimeoutError):
                qrr_status = f"error: {eval_res.get('error_stage', 'stage')} timeout(150s)"
                _append_log(log_path, f"样本超时 {idx}/{total}")
            else:
                qrr_status = f"error: {str(exc)[:120] if exc else 'unknown'}"
                _append_log(log_path, f"样本异常 {idx}/{total}: {type(exc).__name__ if exc else 'UnknownError'}: {str(exc)[:160] if exc else ''}")
                if isinstance(exc, Exception):
                    _append_log(
                        log_path,
                        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=6)).rstrip(),
                    )

        details.append(
            {
                "index": idx,
                "id": item.get("id", ""),
                "stem": item.get("stem", ""),
                "choices": item.get("choices", []),
                "answerKey": gt,
                "baseline_prompt": prompt,
                "baseline_answer": _clip_text(baseline_answer, 400),
                "baseline_pred": baseline_pred,
                "baseline_hit": baseline_hit,
                "qrr_prompt_used": (
                    qrr_result.history[0].get("prompt_before", "")
                    if qrr_result and getattr(qrr_result, "history", None)
                    else ""
                ),
                "qrr_answer": _clip_text(qrr_answer, 160),
                "qrr_pred": qrr_pred,
                "qrr_hit": qrr_hit,
                "baseline_sec": round(baseline_sec, 4),
                "qrr_sec": round(qrr_sec, 4),
                "sample_sec": round(sample_sec, 4),
                "qrr_total_turns": int(eval_res.get("qrr_total_turns", 0)),
                "qrr_is_pass": qrr_pass,
                "qrr_retrieved_template": qrr_result.retrieved_template if qrr_result else None,
                "qrr_retrieval_similarity": qrr_result.retrieved_similarity if qrr_result else None,
                "qrr_retrieval_source_id": qrr_result.retrieval_source_id if qrr_result else None,
                "qrr_retrieval_source_question": qrr_result.retrieval_source_question if qrr_result else None,
                "qrr_abstracted_content": qrr_result.abstracted_content if qrr_result else None,
                "qrr_history": qrr_result.history if qrr_result else [],
                "status": qrr_status,
            }
        )

        processed = idx
        flush_partial()

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "log_path": str(log_path),
        "partial_path": str(partial_path),
        "started": started,
        "processed": processed,
        "interrupted": False,
        "interruption_reason": "",
        "switched_to_cpu": evaluator.switched_to_cpu,
        "total": total,
        "errors": errors,
        "baseline_correct": baseline_correct,
        "baseline_acc": (baseline_correct / total) if total else 0.0,
        "qrr_correct": qrr_correct,
        "qrr_acc": (qrr_correct / total) if total else 0.0,
        "qrr_pass_rate": (qrr_pass_count / total) if total else 0.0,
        "qrr_pass_count": qrr_pass_count,
        "baseline_total_sec": baseline_total_sec,
        "qrr_total_sec": qrr_total_sec,
        "sample_total_sec": sample_total_sec,
        "baseline_avg_sec": (baseline_total_sec / total) if total else 0.0,
        "qrr_avg_sec": (qrr_total_sec / total) if total else 0.0,
        "sample_avg_sec": (sample_total_sec / total) if total else 0.0,
        "eval_wall_time_sec": time.perf_counter() - eval_started_at,
        "peak_rss_gib": _get_peak_rss_gib(),
        "peak_cuda_memory_gib": _get_peak_cuda_memory_gib(),
        "details": details,
    }

    chunk_rows = _build_chunk_accuracy_rows(details=details, chunk_size=100)
    if chunk_rows:
        try:
            curve_path = _save_chunk_accuracy_curve_png(
                chunk_rows=chunk_rows,
                output_dir=output_dir,
                output_prefix=output_prefix,
                dataset_name="csqa",
                ts=ts,
            )
            payload["chunk_accuracy_curve_path"] = str(curve_path)
            payload["chunk_accuracy"] = chunk_rows
            _append_log(log_path, f"已保存分段准确率曲线: {curve_path}")
        except Exception as exc:
            payload["chunk_accuracy_curve_path"] = ""
            payload["chunk_accuracy"] = chunk_rows
            _append_log(log_path, f"分段准确率曲线保存失败: {exc}")

    _save_json(payload, json_out)
    _append_log(
        log_path,
        (
            f"评测结束: baseline_acc={payload['baseline_acc']:.4f}, "
            f"qrr_acc={payload['qrr_acc']:.4f}, sample_avg_sec={payload['sample_avg_sec']:.3f}, "
            f"peak_cuda_gib={payload['peak_cuda_memory_gib']:.3f}, peak_rss_gib={payload['peak_rss_gib']:.3f}, "
            f"errors={errors}, switched_to_cpu={evaluator.switched_to_cpu}"
        ),
    )
    return json_out


def run_strategyqa_eval_cli(
    input_json: str,
    eval_count: int,
    max_turns: int,
    output_prefix: str,
    resume_from: str,
    enable_questioner_retrieval: bool = True,
    enable_memory_save: bool = True,
    enable_graph_build: bool = True,
) -> Path:
    rows = _parse_strategyqa(input_json)
    samples = rows[: min(eval_count, len(rows))]
    if not samples:
        csqa_rows = _parse_commonsenseqa(input_json)
        if csqa_rows:
            raise ValueError(
                "检测到输入更像 CommonsenseQA 格式，请改用 `csqa-eval` 命令，"
                "例如: python run_local_tools.py csqa-eval --input-jsonl <path> --eval-count 300 --max-turns 3"
            )
        raise ValueError("未解析到有效 StrategyQA 样本。")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("/usrhome/junrong/agent-sys/outputs")
    if resume_from:
        partial_path = Path(resume_from)
        if not partial_path.exists():
            raise FileNotFoundError(f"断点文件不存在: {partial_path}")
        state = load_partial_state(partial_path)
        if state is None:
            raise ValueError(f"断点文件无法解析: {partial_path}")
        log_path = Path(state.get("log_path", str(output_dir / f"{output_prefix}_{ts}.log")))
        base = state
    else:
        log_path = output_dir / f"{output_prefix}_{ts}.log"
        base = {}

    partial_path = log_path.with_suffix(".partial.json")
    json_out = output_dir / f"{output_prefix}_{ts}.json"

    evaluator = LocalCSQAEvaluator(
        model_cfg=ModelLoaderConfig(),
        max_turns=max_turns,
        enable_questioner_retrieval=enable_questioner_retrieval,
        enable_memory_save=enable_memory_save,
        enable_graph_build=enable_graph_build,
    )

    total = len(samples)
    eval_started_at = time.perf_counter()
    _reset_cuda_peak_memory_stats()
    started = int(base.get("started", 0))
    processed = int(base.get("processed", 0))
    errors = int(base.get("errors", 0))
    baseline_correct = int(base.get("baseline_correct", 0))
    qrr_correct = int(base.get("qrr_correct", base.get("atr_correct", 0)))
    qrr_pass_count = int(base.get("qrr_pass_count", base.get("atr_pass_count", 0)))
    baseline_total_sec = float(base.get("baseline_total_sec", 0.0))
    qrr_total_sec = float(base.get("qrr_total_sec", 0.0))
    sample_total_sec = float(base.get("sample_total_sec", 0.0))
    details: List[Dict[str, Any]] = list(base.get("details", []))

    def flush_partial() -> None:
        write_partial_state(
            partial_path,
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "started": started,
                "processed": processed,
                "total": total,
                "errors": errors,
                "baseline_correct": baseline_correct,
                "qrr_correct": qrr_correct,
                "qrr_pass_count": qrr_pass_count,
                "baseline_total_sec": baseline_total_sec,
                "qrr_total_sec": qrr_total_sec,
                "sample_total_sec": sample_total_sec,
                "details": details,
                "log_path": str(log_path),
            },
        )

    _append_log(
        log_path,
        (
            f"StrategyQA 评测开始 total={total}, max_turns={max_turns}, resume={bool(resume_from)}, "
            f"retrieval={enable_questioner_retrieval}, memory_save={enable_memory_save}, graph_build={enable_graph_build}"
        ),
    )

    for idx in range(processed + 1, total + 1):
        started = idx
        item = samples[idx - 1]
        prompt = _build_strategyqa_prompt(item["question"])
        qrr_question = _build_strategyqa_content(item["question"])
        gt = item["answerKey"]
        _append_log(log_path, f"开始样本 {idx}/{total}, id={item.get('id', '')}, gt={gt}")

        baseline_llm = evaluator.eval_llm.bind(
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            do_sample=False,
        )
        eval_res = run_eval_sample(
            prompt=prompt,
            qrr_question=qrr_question,
            choices=item["choices"],
            gt=gt,
            dataset_type="StrategyQA",
            timeout_sec=evaluator.timeout_sec,
            run_with_timeout=_run_with_timeout,
            baseline_infer=lambda p: baseline_llm.invoke(to_chatml(p)),
            qrr_infer=lambda q, d, g: evaluator.eval_loop.run(question=q, question_type=d, ground_truth=g),
            llm_output_to_text=_llm_output_to_text,
            extract_choice_label=_extract_choice_label,
        )

        qrr_result = eval_res.get("qrr_result")
        baseline_sec = float(eval_res.get("baseline_sec", 0.0) or 0.0)
        qrr_sec = float(eval_res.get("qrr_sec", 0.0) or 0.0)
        sample_sec = float(eval_res.get("sample_sec", 0.0) or 0.0)
        baseline_total_sec += baseline_sec
        qrr_total_sec += qrr_sec
        sample_total_sec += sample_sec
        baseline_answer = str(eval_res.get("baseline_answer", ""))
        baseline_pred = str(eval_res.get("baseline_pred", ""))
        baseline_hit = bool(eval_res.get("baseline_hit", False))
        qrr_answer = str(eval_res.get("qrr_answer", ""))
        qrr_pred = str(eval_res.get("qrr_pred", ""))
        qrr_hit = bool(eval_res.get("qrr_hit", False))
        qrr_pass = bool(eval_res.get("qrr_is_pass", False))

        if baseline_hit:
            baseline_correct += 1
        if qrr_hit:
            qrr_correct += 1
        if qrr_pass:
            qrr_pass_count += 1

        if eval_res.get("status") == "ok":
            qrr_status = "ok"
            _append_log(
                log_path,
                (
                    f"样本完成 {idx}/{total}: baseline_pred={baseline_pred or '-'} "
                    f"qrr_pred={qrr_pred or '-'} baseline_hit={baseline_hit} qrr_hit={qrr_hit}"
                ),
            )
        else:
            errors += 1
            exc = eval_res.get("exception")
            if isinstance(exc, Exception) and _is_fatal_cuda_error(exc) and not evaluator.switched_to_cpu:
                _append_log(log_path, "检测到致命 CUDA 错误，尝试切换 CPU...")
                try:
                    evaluator.fallback_cpu()
                    _append_log(log_path, "已切换到 CPU 模式。")
                except Exception as switch_exc:
                    _append_log(log_path, f"CPU 回退失败: {switch_exc}")

            if isinstance(exc, FuturesTimeoutError):
                qrr_status = f"error: {eval_res.get('error_stage', 'stage')} timeout(150s)"
                _append_log(log_path, f"样本超时 {idx}/{total}")
            else:
                qrr_status = f"error: {str(exc)[:120] if exc else 'unknown'}"
                _append_log(log_path, f"样本异常 {idx}/{total}: {type(exc).__name__ if exc else 'UnknownError'}: {str(exc)[:160] if exc else ''}")
                if isinstance(exc, Exception):
                    _append_log(
                        log_path,
                        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=6)).rstrip(),
                    )

        details.append(
            {
                "index": idx,
                "id": item.get("id", ""),
                "question": item.get("question", ""),
                "choices": item.get("choices", []),
                "answerKey": gt,
                "baseline_prompt": prompt,
                "baseline_answer": _clip_text(baseline_answer, 220),
                "baseline_pred": baseline_pred,
                "baseline_hit": baseline_hit,
                "qrr_prompt_used": (
                    qrr_result.history[0].get("prompt_before", "")
                    if qrr_result and getattr(qrr_result, "history", None)
                    else ""
                ),
                "qrr_answer": _clip_text(qrr_answer, 120),
                "qrr_pred": qrr_pred,
                "qrr_hit": qrr_hit,
                "baseline_sec": round(baseline_sec, 4),
                "qrr_sec": round(qrr_sec, 4),
                "sample_sec": round(sample_sec, 4),
                "qrr_total_turns": int(eval_res.get("qrr_total_turns", 0)),
                "qrr_is_pass": qrr_pass,
                "qrr_retrieved_template": qrr_result.retrieved_template if qrr_result else None,
                "qrr_retrieval_similarity": qrr_result.retrieved_similarity if qrr_result else None,
                "qrr_retrieval_source_id": qrr_result.retrieval_source_id if qrr_result else None,
                "qrr_retrieval_source_question": qrr_result.retrieval_source_question if qrr_result else None,
                "qrr_abstracted_content": qrr_result.abstracted_content if qrr_result else None,
                "qrr_history": qrr_result.history if qrr_result else [],
                "status": qrr_status,
            }
        )

        processed = idx
        flush_partial()

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": "StrategyQA",
        "log_path": str(log_path),
        "partial_path": str(partial_path),
        "started": started,
        "processed": processed,
        "interrupted": False,
        "interruption_reason": "",
        "switched_to_cpu": evaluator.switched_to_cpu,
        "total": total,
        "errors": errors,
        "baseline_correct": baseline_correct,
        "baseline_acc": (baseline_correct / total) if total else 0.0,
        "qrr_correct": qrr_correct,
        "qrr_acc": (qrr_correct / total) if total else 0.0,
        "qrr_pass_rate": (qrr_pass_count / total) if total else 0.0,
        "qrr_pass_count": qrr_pass_count,
        "baseline_total_sec": baseline_total_sec,
        "qrr_total_sec": qrr_total_sec,
        "sample_total_sec": sample_total_sec,
        "baseline_avg_sec": (baseline_total_sec / total) if total else 0.0,
        "qrr_avg_sec": (qrr_total_sec / total) if total else 0.0,
        "sample_avg_sec": (sample_total_sec / total) if total else 0.0,
        "eval_wall_time_sec": time.perf_counter() - eval_started_at,
        "peak_rss_gib": _get_peak_rss_gib(),
        "peak_cuda_memory_gib": _get_peak_cuda_memory_gib(),
        "details": details,
    }

    chunk_rows = _build_chunk_accuracy_rows(details=details, chunk_size=100)
    if chunk_rows:
        try:
            curve_path = _save_chunk_accuracy_curve_png(
                chunk_rows=chunk_rows,
                output_dir=output_dir,
                output_prefix=output_prefix,
                dataset_name="strategyqa",
                ts=ts,
            )
            payload["chunk_accuracy_curve_path"] = str(curve_path)
            payload["chunk_accuracy"] = chunk_rows
            _append_log(log_path, f"已保存分段准确率曲线: {curve_path}")
        except Exception as exc:
            payload["chunk_accuracy_curve_path"] = ""
            payload["chunk_accuracy"] = chunk_rows
            _append_log(log_path, f"分段准确率曲线保存失败: {exc}")

    _save_json(payload, json_out)
    _append_log(
        log_path,
        (
            f"StrategyQA 评测结束: baseline_acc={payload['baseline_acc']:.4f}, "
            f"qrr_acc={payload['qrr_acc']:.4f}, sample_avg_sec={payload['sample_avg_sec']:.3f}, "
            f"peak_cuda_gib={payload['peak_cuda_memory_gib']:.3f}, peak_rss_gib={payload['peak_rss_gib']:.3f}, "
            f"errors={errors}, switched_to_cpu={evaluator.switched_to_cpu}"
        ),
    )
    return json_out


def run_single(
    question: str,
    max_turns: int,
    image_path: str = "",
    vl_model_path: str = "/usrhome/junrong/agent-sys/Qwen3-VL-8B-Instruct-4bit-GPTQ",
    vl_backend: str = "auto",
    vl_base_url: str = "http://127.0.0.1:3001/v1",
    vl_model_name: str = "Qwen3-VL-8B-Instruct-4bit-GPTQ",
) -> None:
    extra_context = "无"
    question_type = "通用"

    if image_path and image_path.strip():
        try:
            captioner = VisionCaptioner(
                config=VisionCaptionerConfig(
                    model_name_or_path=vl_model_path,
                    backend=vl_backend,
                    vllm_base_url=vl_base_url,
                    vllm_model_name=vl_model_name,
                )
            )
            image_desc = captioner.describe_image(
                image_path=image_path.strip(),
                question_hint=question,
            )
        except Exception as exc:
            raise RuntimeError(
                f"图片描述阶段失败，请检查 --image-path 与 Qwen3-VL 环境: {exc}"
            ) from exc

        extra_context = f"【图片描述】\n{image_desc}"
        question_type = "多模态问答"

    loop = QRRMainLoop(config=MainLoopConfig(max_turns=max_turns))
    result = loop.run(
        question=question,
        question_type=question_type,
        extra_context=extra_context,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


def run_batch(input_jsonl: str, max_turns: int, output: str) -> None:
    questions = _parse_jsonl_questions(input_jsonl)
    loop = QRRMainLoop(config=MainLoopConfig(max_turns=max_turns))
    rows: List[Dict[str, Any]] = []
    for idx, q in enumerate(questions, start=1):
        res = loop.run(question=q)
        rows.append(
            {
                "index": idx,
                "question": q,
                "is_pass": res.is_pass,
                "total_turns": res.total_turns,
                "final_answer": _clip_text(res.final_answer, 220),
            }
        )
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total": len(rows),
        "records": rows,
    }
    _save_json(payload, Path(output))
    print(f"批测完成: {output}")


def run_compare(question: str, max_turns: int, output: str) -> None:
    llm = build_langchain_llm(ModelLoaderConfig(max_new_tokens=384, context_window=3072, temperature=0.2))
    payload = compare_one_question(llm=llm, question=question, max_turns=max_turns)
    _save_json(payload, Path(output))
    print(f"对比完成: {output}")


def run_case(dry_run: bool, max_turns: int, output: str) -> None:
    payload = run_case_study(dry_run=dry_run, max_turns=max_turns)
    _save_json(payload, Path(output))
    print(f"Case Study 完成: {output}")


def run_knowledge(action: str, limit: int) -> None:
    mm = MemoryManager()
    if action == "reset":
        mm.reset_collection()
        print("知识库已重置")
        return

    rows = mm.list_cases(limit=limit)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def run_ablation_eval_cli(
    dataset: str,
    input_path: str,
    eval_count: int,
    output_prefix: str,
    resume_from: str,
) -> Path:
    """一键运行常用消融组合并输出汇总表。"""
    output_dir = Path("/usrhome/junrong/agent-sys/outputs")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    partial_summary_out = output_dir / f"{output_prefix}_{dataset}_ablation_summary_partial_{ts}.json"
    combos = [
        {
            "name": "full_qrr",
            "max_turns": 3,
            "enable_questioner_retrieval": True,
            "enable_memory_save": True,
            "enable_graph_build": True,
        },
        {
            "name": "wo_retrieval",
            "max_turns": 3,
            "enable_questioner_retrieval": False,
            "enable_memory_save": True,
            "enable_graph_build": True,
        },
        {
            "name": "wo_memory_save",
            "max_turns": 3,
            "enable_questioner_retrieval": True,
            "enable_memory_save": False,
            "enable_graph_build": False,
        },
        {
            "name": "wo_reflection_loop",
            "max_turns": 1,
            "enable_questioner_retrieval": True,
            "enable_memory_save": True,
            "enable_graph_build": True,
        },
        {
            "name": "base_like",
            "max_turns": 1,
            "enable_questioner_retrieval": False,
            "enable_memory_save": False,
            "enable_graph_build": False,
        },
    ]

    summary_rows: List[Dict[str, Any]] = []
    run_outputs: List[str] = []

    for idx, item in enumerate(combos, start=1):
        print(
            f"[ablation] ({idx}/{len(combos)}) {item['name']} | "
            f"max_turns={item['max_turns']} retrieval={item['enable_questioner_retrieval']} "
            f"memory_save={item['enable_memory_save']} graph={item['enable_graph_build']}"
        )
        run_prefix = f"{output_prefix}_{dataset}_{item['name']}"
        if dataset == "csqa":
            out_path = run_csqa_eval_cli(
                input_jsonl=input_path,
                eval_count=eval_count,
                max_turns=item["max_turns"],
                output_prefix=run_prefix,
                resume_from=resume_from,
                enable_questioner_retrieval=item["enable_questioner_retrieval"],
                enable_memory_save=item["enable_memory_save"],
                enable_graph_build=item["enable_graph_build"],
            )
        else:
            out_path = run_strategyqa_eval_cli(
                input_json=input_path,
                eval_count=eval_count,
                max_turns=item["max_turns"],
                output_prefix=run_prefix,
                resume_from=resume_from,
                enable_questioner_retrieval=item["enable_questioner_retrieval"],
                enable_memory_save=item["enable_memory_save"],
                enable_graph_build=item["enable_graph_build"],
            )

        payload = json.loads(Path(out_path).read_text(encoding="utf-8"))
        summary_rows.append(
            {
                "experiment": item["name"],
                "dataset": dataset,
                "max_turns": item["max_turns"],
                "enable_questioner_retrieval": item["enable_questioner_retrieval"],
                "enable_memory_save": item["enable_memory_save"],
                "enable_graph_build": item["enable_graph_build"],
                "baseline_acc": payload.get("baseline_acc", 0.0),
                "qrr_acc": payload.get("qrr_acc", 0.0),
                "qrr_pass_rate": payload.get("qrr_pass_rate", 0.0),
                "delta_acc": float(payload.get("qrr_acc", 0.0)) - float(payload.get("baseline_acc", 0.0)),
                "errors": payload.get("errors", 0),
                "output_json": str(out_path),
            }
        )
        run_outputs.append(str(out_path))

        # 每跑完一组都落盘中间汇总，避免中途中断后看不到已完成结果。
        _save_json(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "dataset": dataset,
                "input": input_path,
                "eval_count": eval_count,
                "status": f"running {idx}/{len(combos)}",
                "runs": run_outputs,
                "summary": summary_rows,
            },
            partial_summary_out,
        )

    summary_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset,
        "input": input_path,
        "eval_count": eval_count,
        "runs": run_outputs,
        "summary": summary_rows,
    }
    summary_out = output_dir / f"{output_prefix}_{dataset}_ablation_summary_{ts}.json"
    _save_json(summary_payload, summary_out)
    print(f"[ablation] done. summary={summary_out}")
    return summary_out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="本地命令行工具：封装前端核心能力")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("single", help="单次问答")
    p_single.add_argument("--question", required=True)
    p_single.add_argument("--max-turns", type=int, default=3)
    p_single.add_argument(
        "--image-path",
        default="",
        help="可选图片路径；提供后将先调用 Qwen3-VL 生成图片描述并作为额外上下文注入 QRR。",
    )
    p_single.add_argument(
        "--vl-model-path",
        default="/usrhome/junrong/agent-sys/Qwen3-VL-8B-Instruct-4bit-GPTQ",
        help="Qwen3-VL 模型目录（仅在 --image-path 非空时生效）。",
    )
    p_single.add_argument(
        "--vl-backend",
        choices=["auto", "transformers", "vllm"],
        default="auto",
        help="视觉描述后端：auto(先transformers后vllm)/transformers/vllm。",
    )
    p_single.add_argument(
        "--vl-base-url",
        default="http://127.0.0.1:3001/v1",
        help="vLLM OpenAI 接口地址（仅 vl-backend=vllm 或 auto 回退时生效）。",
    )
    p_single.add_argument(
        "--vl-model-name",
        default="Qwen3-VL-8B-Instruct-4bit-GPTQ",
        help="vLLM 服务中的模型名（仅 vl-backend=vllm 或 auto 回退时生效）。",
    )

    p_batch = sub.add_parser("batch", help="JSONL 批量问答")
    p_batch.add_argument("--input-jsonl", required=True)
    p_batch.add_argument("--max-turns", type=int, default=3)
    p_batch.add_argument("--output", default="/usrhome/junrong/agent-sys/outputs/local_batch_results.json")

    p_compare = sub.add_parser("compare", help="同模型 Baseline vs QRR 对比")
    p_compare.add_argument("--question", required=True)
    p_compare.add_argument("--max-turns", type=int, default=3)
    p_compare.add_argument("--output", default="/usrhome/junrong/agent-sys/outputs/local_compare_results.json")

    p_case = sub.add_parser("case-study", help="运行 Case Study")
    p_case.add_argument("--dry-run", action="store_true")
    p_case.add_argument("--max-turns", type=int, default=3)
    p_case.add_argument("--output", default="/usrhome/junrong/agent-sys/outputs/local_case_study_results.json")

    p_csqa = sub.add_parser("csqa-eval", help="CommonsenseQA 评测（支持断点续跑）")
    p_csqa.add_argument("--input-jsonl", required=True)
    p_csqa.add_argument("--eval-count", type=int, default=50)
    p_csqa.add_argument("--max-turns", type=int, default=3)
    p_csqa.add_argument("--output-prefix", default="csqa_eval_local")
    p_csqa.add_argument("--resume-from", default="", help="传入 .partial.json 继续评测")
    p_csqa.add_argument("--disable-retrieval", action="store_true", help="关闭问模块检索复用")
    p_csqa.add_argument("--disable-memory-save", action="store_true", help="关闭记模块写库")
    p_csqa.add_argument("--disable-graph-build", action="store_true", help="关闭图谱构建")

    p_sqa = sub.add_parser("strategyqa-eval", help="StrategyQA 评测（支持断点续跑）")
    p_sqa.add_argument(
        "--input-json",
        default="/usrhome/junrong/agent-sys/strategyqa/test.json",
        help="StrategyQA 数据文件（JSON 数组或 JSONL）",
    )
    p_sqa.add_argument("--eval-count", type=int, default=300)
    p_sqa.add_argument("--max-turns", type=int, default=3)
    p_sqa.add_argument("--output-prefix", default="strategyqa_eval_local")
    p_sqa.add_argument("--resume-from", default="", help="传入 .partial.json 继续评测")
    p_sqa.add_argument("--disable-retrieval", action="store_true", help="关闭问模块检索复用")
    p_sqa.add_argument("--disable-memory-save", action="store_true", help="关闭记模块写库")
    p_sqa.add_argument("--disable-graph-build", action="store_true", help="关闭图谱构建")

    p_ablation = sub.add_parser("ablation-eval", help="一键运行消融实验并输出汇总")
    p_ablation.add_argument("--dataset", choices=["csqa", "strategyqa"], required=True)
    p_ablation.add_argument("--input", required=True, help="数据文件路径：csqa 用 jsonl，strategyqa 用 json/jsonl")
    p_ablation.add_argument("--eval-count", type=int, default=200)
    p_ablation.add_argument("--output-prefix", default="ablation_eval")
    p_ablation.add_argument("--resume-from", default="", help="传入 .partial.json 继续评测（会作用于每组实验）")

    p_kg = sub.add_parser("knowledge", help="知识库管理")
    p_kg.add_argument("--action", choices=["list", "reset"], default="list")
    p_kg.add_argument("--limit", type=int, default=200)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.cmd == "single":
        run_single(
            args.question,
            args.max_turns,
            image_path=args.image_path,
            vl_model_path=args.vl_model_path,
            vl_backend=args.vl_backend,
            vl_base_url=args.vl_base_url,
            vl_model_name=args.vl_model_name,
        )
    elif args.cmd == "batch":
        run_batch(args.input_jsonl, args.max_turns, args.output)
    elif args.cmd == "compare":
        run_compare(args.question, args.max_turns, args.output)
    elif args.cmd == "case-study":
        run_case(args.dry_run, args.max_turns, args.output)
    elif args.cmd == "csqa-eval":
        out = run_csqa_eval_cli(
            input_jsonl=args.input_jsonl,
            eval_count=args.eval_count,
            max_turns=args.max_turns,
            output_prefix=args.output_prefix,
            resume_from=args.resume_from,
            enable_questioner_retrieval=not args.disable_retrieval,
            enable_memory_save=not args.disable_memory_save,
            enable_graph_build=not args.disable_graph_build,
        )
        print(f"CSQA 评测完成: {out}")
    elif args.cmd == "strategyqa-eval":
        out = run_strategyqa_eval_cli(
            input_json=args.input_json,
            eval_count=args.eval_count,
            max_turns=args.max_turns,
            output_prefix=args.output_prefix,
            resume_from=args.resume_from,
            enable_questioner_retrieval=not args.disable_retrieval,
            enable_memory_save=not args.disable_memory_save,
            enable_graph_build=not args.disable_graph_build,
        )
        print(f"StrategyQA 评测完成: {out}")
    elif args.cmd == "ablation-eval":
        out = run_ablation_eval_cli(
            dataset=args.dataset,
            input_path=args.input,
            eval_count=args.eval_count,
            output_prefix=args.output_prefix,
            resume_from=args.resume_from,
        )
        print(f"消融汇总已生成: {out}")
    elif args.cmd == "knowledge":
        run_knowledge(args.action, args.limit)


if __name__ == "__main__":
    main()
