#!/usr/bin/env bash
set -e

# 定位到正确的目录
cd "$(dirname "$0")"

echo "[INFO] ========================================="
echo "[INFO] 准备启动 QRR 视觉模型服务 (端口 3001) ..."
echo "[INFO] ========================================="
# 在后台启动 vLLM 服务
bash scripts/start_qwen3vl_vllm.sh &
VLLM_PID=$!

echo "[INFO] 稍微等待，让视觉模型开始加载入显存..."
sleep 3

echo ""
echo "[INFO] ========================================="
echo "[INFO] 准备启动 QRR 前端面板 Streamlit ..."
echo "[INFO] ========================================="
# 在后台启动 Streamlit 进程
streamlit run app.py --server.headless true --server.port 8507 &
ST_PID=$!

echo ""
echo "[INFO] ========================================="
echo "[INFO] 所有服务指令已发出！"
echo "[INFO] Streamlit 面板地址: http://127.0.0.1:8507"
echo "[INFO] 按 Ctrl+C 可以同时安全关闭前端和视觉后端释放显存。"
echo "[INFO] ========================================="

# 捕捉 Ctrl+C (SIGINT) 和 kill (SIGTERM)
trap "echo -e '\n[INFO] 收到退出信号，正在同时关闭前端页面与视觉后端服务...'; kill -TERM $VLLM_PID $ST_PID 2>/dev/null; wait $VLLM_PID $ST_PID 2>/dev/null; echo '[INFO] 所有服务已安全退出，显存已释放。'; exit" INT TERM

# 等待 Streamlit 进程的结束
wait $ST_PID
