from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def append_eval_log(log_path: Path, message: str, *, with_timestamp: bool = True) -> str:
    """向日志文件追加一行，并返回实际写入内容。"""
    text = str(message).rstrip("\n")
    if with_timestamp:
        ts = datetime.now().strftime("%H:%M:%S")
        text = f"[{ts}] {text}"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(text + "\n")
    return text


def load_partial_state(partial_path: str | Path) -> Optional[Dict[str, Any]]:
    """读取断点快照，失败时返回 None。"""
    path = Path(partial_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_partial_state(partial_path: Path, payload: Dict[str, Any]) -> None:
    """写入断点快照 JSON。"""
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
