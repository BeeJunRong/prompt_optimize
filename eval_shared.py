from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw


def build_chunk_accuracy_core(details: List[Dict[str, Any]], chunk_size: int = 100) -> List[Dict[str, Any]]:
    """按分段统计 Baseline/QRR 准确率，返回统一字段。"""
    if not details or chunk_size <= 0:
        return []

    rows: List[Dict[str, Any]] = []
    total = len(details)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk = details[start:end]
        n = len(chunk)
        if n == 0:
            continue

        baseline_hits = sum(1 for x in chunk if bool(x.get("baseline_hit", False)))
        qrr_hits = sum(1 for x in chunk if bool(x.get("qrr_hit", x.get("atr_hit", False))))
        rows.append(
            {
                "range": f"{start + 1}-{end}",
                "count": n,
                "baseline_acc": baseline_hits / n,
                "qrr_acc": qrr_hits / n,
            }
        )
    return rows


def as_ui_chunk_rows(core_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """将统一字段映射为前端展示字段。"""
    return [
        {
            "区间": row["range"],
            "样本数": row["count"],
            "Baseline准确率": row["baseline_acc"],
            "QRR准确率": row["qrr_acc"],
        }
        for row in core_rows
    ]


def save_chunk_accuracy_curve_png(
    *,
    rows: List[Dict[str, Any]],
    output_path: Path,
    dataset_name: str,
    range_key: str,
    baseline_key: str,
    qrr_key: str,
) -> Path:
    """根据给定字段绘制并保存分段准确率曲线图。"""
    if not rows:
        raise ValueError("无可绘制的分段准确率数据。")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 1200, 700
    left, right, top, bottom = 90, 50, 70, 110
    plot_w = width - left - right
    plot_h = height - top - bottom

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((left, 25), f"{dataset_name} 每100题分段准确率", fill="black")
    draw.line((left, top, left, top + plot_h), fill="black", width=2)
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="black", width=2)

    for i in range(6):
        yv = i / 5
        y = int(top + plot_h - yv * plot_h)
        draw.line((left - 6, y, left, y), fill="black", width=1)
        draw.text((15, y - 8), f"{yv:.1f}", fill="black")

    n = len(rows)
    if n == 1:
        x_positions = [left + plot_w // 2]
    else:
        x_positions = [left + int(i * plot_w / (n - 1)) for i in range(n)]

    baseline_points = []
    qrr_points = []
    for idx, row in enumerate(rows):
        x = x_positions[idx]
        y_b = int(top + plot_h - float(row.get(baseline_key, 0.0)) * plot_h)
        y_q = int(top + plot_h - float(row.get(qrr_key, 0.0)) * plot_h)
        baseline_points.append((x, y_b))
        qrr_points.append((x, y_q))
        draw.text((x - 25, top + plot_h + 12), str(row.get(range_key, "")), fill="black")

    if len(baseline_points) >= 2:
        draw.line(baseline_points, fill="#1f77b4", width=3)
    if len(qrr_points) >= 2:
        draw.line(qrr_points, fill="#d62728", width=3)

    for x, y in baseline_points:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#1f77b4")
    for x, y in qrr_points:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#d62728")

    legend_y = height - 45
    draw.line((left, legend_y, left + 30, legend_y), fill="#1f77b4", width=3)
    draw.text((left + 40, legend_y - 10), "Baseline", fill="black")
    draw.line((left + 190, legend_y, left + 220, legend_y), fill="#d62728", width=3)
    draw.text((left + 230, legend_y - 10), "QRR", fill="black")

    img.save(output_path)
    return output_path
