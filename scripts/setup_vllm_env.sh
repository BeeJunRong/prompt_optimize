#!/usr/bin/env bash
set -euo pipefail

# Minimal-risk separate env for vLLM service.
# This avoids disturbing the existing `agent` env used by QRR.
ENV_NAME="vlm"
PY_VER="3.10"
PIP_INDEX_URL_DEFAULT="https://pypi.tuna.tsinghua.edu.cn/simple"
PIP_TRUSTED_HOST_DEFAULT="pypi.tuna.tsinghua.edu.cn"
PIP_RESUME_RETRIES_DEFAULT="50"
PIP_TIMEOUT_DEFAULT="120"

PIP_INDEX_URL="${PIP_INDEX_URL:-$PIP_INDEX_URL_DEFAULT}"
PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-$PIP_TRUSTED_HOST_DEFAULT}"
PIP_RESUME_RETRIES="${PIP_RESUME_RETRIES:-$PIP_RESUME_RETRIES_DEFAULT}"
PIP_TIMEOUT="${PIP_TIMEOUT:-$PIP_TIMEOUT_DEFAULT}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'USAGE'
Usage: bash scripts/setup_vllm_env.sh

Create a dedicated conda env `vlm` and install vLLM there.
This script intentionally keeps the existing `agent` env unchanged.

Optional env vars:
  PIP_INDEX_URL        default: https://pypi.tuna.tsinghua.edu.cn/simple
  PIP_TRUSTED_HOST     default: pypi.tuna.tsinghua.edu.cn
  PIP_RESUME_RETRIES   default: 50
  PIP_TIMEOUT          default: 120
USAGE
  exit 0
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda 未找到，请先安装/初始化 conda。"
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[INFO] conda 环境 ${ENV_NAME} 已存在，跳过创建。"
else
  echo "[INFO] 创建 conda 环境 ${ENV_NAME} (python=${PY_VER}) ..."
  conda create -y -n "${ENV_NAME}" "python=${PY_VER}"
fi

echo "[INFO] 安装 vLLM 到 ${ENV_NAME} ..."
echo "[INFO] 使用镜像源: ${PIP_INDEX_URL}"
echo "[INFO] 下载重试配置: resume_retries=${PIP_RESUME_RETRIES}, timeout=${PIP_TIMEOUT}s"

conda run -n "${ENV_NAME}" python -m pip install --upgrade pip \
  -i "${PIP_INDEX_URL}" \
  --trusted-host "${PIP_TRUSTED_HOST}" \
  --default-timeout "${PIP_TIMEOUT}" \
  --retries 20

conda run -n "${ENV_NAME}" python -m pip install "vllm>=0.5.5" \
  -i "${PIP_INDEX_URL}" \
  --trusted-host "${PIP_TRUSTED_HOST}" \
  --default-timeout "${PIP_TIMEOUT}" \
  --resume-retries "${PIP_RESUME_RETRIES}" \
  --retries 20

echo "[OK] 已完成。可执行："
echo "  conda run -n ${ENV_NAME} vllm --version"
