#!/usr/bin/env bash
set -euo pipefail

# Start vLLM OpenAI-compatible service for Qwen3-VL GPTQ model.
# Usage:
#   bash scripts/start_qwen3vl_vllm.sh
# Optional env:
#   MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct-4bit-GPTQ
#   PORT=3001
#   GPU_ID=2
#   GPU_UTIL=0.45
#   MAX_MODEL_LEN=8192
#   KV_CACHE_DTYPE=fp8
#   SERVED_NAME=Qwen3-VL-8B-Instruct-4bit-GPTQ

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'USAGE'
Usage: bash scripts/start_qwen3vl_vllm.sh

Environment variables:
  MODEL_PATH   Qwen3-VL local model directory
  PORT         vLLM service port (default 3001)
  GPU_ID       Target GPU index. If empty, script auto-picks max free-memory GPU.
  GPU_UTIL     --gpu-memory-utilization (default 0.45)
  MAX_MODEL_LEN  vLLM max model length (default 8192, lower uses less VRAM)
  KV_CACHE_DTYPE vLLM kv cache dtype (default fp8)
  SERVED_NAME  OpenAI model name to expose (default Qwen3-VL-8B-Instruct-4bit-GPTQ)
USAGE
  exit 0
fi

MODEL_PATH="${MODEL_PATH:-/usrhome/junrong/agent-sys/Qwen3-VL-8B-Instruct-4bit-GPTQ}"
PORT="${PORT:-3001}"
GPU_ID="${GPU_ID:-}"
GPU_UTIL="${GPU_UTIL:-0.45}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
SERVED_NAME="${SERVED_NAME:-Qwen3-VL-8B-Instruct-4bit-GPTQ}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda 未找到。"
  exit 1
fi

if [ ! -d "${MODEL_PATH}" ]; then
  echo "[ERROR] 模型目录不存在: ${MODEL_PATH}"
  exit 1
fi

if ! conda run -n vlm python -c "import vllm" >/dev/null 2>&1; then
  echo "[ERROR] 检测到 vlm 环境尚未安装 vllm。请先执行:"
  echo "  bash scripts/setup_vllm_env.sh"
  exit 1
fi

if [[ -z "${GPU_ID}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_ID="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t',' -k2 -nr | head -n1 | cut -d',' -f1 | xargs)"
  else
    GPU_ID="0"
  fi
fi

echo "[INFO] 启动 vLLM 服务..."
echo "[INFO] MODEL_PATH=${MODEL_PATH}"
echo "[INFO] PORT=${PORT}"
echo "[INFO] GPU_ID=${GPU_ID}"
echo "[INFO] GPU_UTIL=${GPU_UTIL}"
echo "[INFO] MAX_MODEL_LEN=${MAX_MODEL_LEN}"
echo "[INFO] KV_CACHE_DTYPE=${KV_CACHE_DTYPE}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" conda run -n vlm vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --served-model-name "${SERVED_NAME}" \
  --quantization "gptq_marlin" \
  --dtype "float16" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --limit-mm-per-prompt '{"image":1,"video":0}'
