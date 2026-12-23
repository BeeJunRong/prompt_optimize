from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path


def main() -> None:
	parser = argparse.ArgumentParser(description="安全清理本地 Chroma 数据目录")
	parser.add_argument(
		"--path",
		default="chroma_data",
		help="要清理的数据目录（默认: chroma_data）",
	)
	parser.add_argument(
		"--backup",
		action="store_true",
		help="删除前先备份到 outputs/chroma_backups/",
	)
	parser.add_argument(
		"--yes-i-know",
		action="store_true",
		help="确认执行删除（必须显式传入）",
	)
	args = parser.parse_args()

	target = Path(args.path).resolve()
	workspace_root = Path(__file__).resolve().parent
	allowed_root = (workspace_root / "chroma_data").resolve()

	if target != allowed_root:
		raise SystemExit(
			f"拒绝执行：仅允许清理 {allowed_root}，当前传入为 {target}"
		)

	if not args.yes_i_know:
		raise SystemExit(
			"安全保护已触发：请追加 --yes-i-know 参数后重试。"
		)

	if not target.exists():
		print(f"目录不存在，无需清理: {target}")
		return

	if args.backup:
		backup_dir = workspace_root / "outputs" / "chroma_backups"
		backup_dir.mkdir(parents=True, exist_ok=True)
		ts = datetime.now().strftime("%Y%m%d_%H%M%S")
		backup_path = backup_dir / f"chroma_data_{ts}"
		shutil.copytree(target, backup_path)
		print(f"已备份到: {backup_path}")

	shutil.rmtree(target, ignore_errors=True)
	print(f"Chroma data wiped: {target}")
	print("Memory manager will recreate it on next run.")


if __name__ == "__main__":
	main()
