# prompt_optimize

**QRR（Question–Reflect–Recorder，问-思-记）自进化提示词优化系统。**

同一个基础大模型（Qwen2.5-7B-Instruct）不改动权重，通过「问 → 思 → 记」闭环在推理时持续优化提示词：
命中历史模板时直接复用，未命中时由反思迭代改写 System Prompt，并把每次得到的最优提示词沉淀进本地知识库，实现同题续跑与跨题复用。

- **问（QuestionerModule）**：问题抽象、意图识别、模板检索与轻量重排、候选答案生成
- **思（ReflectorModule）**：PASS/FAIL 判定，失败时内聚调用提示词优化
- **记（RecorderModule）**：模板抽象、ChromaDB 知识库写入、知识图谱构建
- **协调器（QRRMainLoop）**：任务编排、轮次控制、多数投票与结果汇总（统一 `QRRResult`）

## 架构

| 层次 | 技术选型 |
| --- | --- |
| 推理层 | Qwen2.5-7B-Instruct（Transformers + 4bit 量化） |
| 视觉桥接层（可选） | Qwen3-VL-8B-Instruct-4bit-GPTQ，图片 → 文本描述，支持 `auto/transformers/vllm` |
| 编排层 | LangChain LCEL（Prompt → LLM → Parser） |
| 记忆层 | ChromaDB 本地持久化 + sentence-transformers 嵌入 |
| 交互层 | Streamlit 可视化操作与评测 |

图片问题先由 `vision_captioner.py` 生成描述，再作为 `extra_context` 注入 QRR 主循环；纯文本问题直接进入主循环。

## 目录结构

```
app.py                Streamlit 前端（交互 + 评测面板）
main_loop.py          QRRMainLoop 协调器与 QRRResult
questioner.py         问模块：抽象 / 检索重排 / 作答
reflector.py          思模块：PASS 判定与提示词改写
optimizer.py          提示词优化与规则兜底（由思模块内聚调用）
recorder.py           记模块：模板抽象、知识库写入、知识图谱
memory_manager.py     ChromaDB 记忆存取
knowledge_graph.py    知识图谱构建
model_loader.py       模型加载、4bit 量化、OOM 降级
vision_captioner.py   视觉描述桥接（VLM）
run_local_tools.py    本地批量评测与工具入口
compare_baseline_vs_qrr.py  Baseline 与 QRR 对照实验
run_case_study.py     单例剖析
docs/                 需求、架构、工程、部署、用户手册等文档
scripts/              vLLM 环境与视觉服务启动脚本
commonsenseqa/        CommonsenseQA 数据（第三方）
strategyqa/           StrategyQA 数据（第三方）
```

## 环境准备

推荐 Python 3.10–3.12。建议使用 conda 环境，避免与 `.venv` 混用。

```bash
conda create -n agent python=3.11 -y && conda activate agent
pip install -r requirements.txt
```

如需 CUDA 专用 torch 轮子，先按 PyTorch 官方命令安装 `torch`，再执行 `pip install -r requirements.txt`。

## 模型权重

模型权重与向量库、评测产物均不入库（见 `.gitignore`），需自行下载到项目根目录：

- `Qwen2.5-7B-Instruct/` —— 主推理模型
- `Qwen3-VL-8B-Instruct-4bit-GPTQ/` —— 可选视觉桥接模型

代码默认优先读取本地同名目录，缺失时回退到 `from_pretrained` 在线拉取。

## 快速开始

```bash
# 仅文本：启动 Streamlit 面板（http://127.0.0.1:8507）
streamlit run app.py --server.headless true --server.port 8507

# 文本 + 视觉：同时启动 vLLM 视觉服务（端口 3001）与前端
bash start_all.sh
```

## 评测

```bash
python compare_baseline_vs_qrr.py     # Baseline 与 QRR 对照
python run_local_tools.py             # 本地批量评测入口
python run_case_study.py              # 单例过程剖析
```

结果写入 `outputs/`（该目录已在 `.gitignore` 中）。

## 文档

- `docs/系统使用与架构说明.md` —— 模块职责与数据流
- `docs/系统技术框架文档.md` —— 技术框架
- `docs/需求文档.md` / `docs/任务清单文档.md`
- `docs/工程文档/` —— 总工程文档、设计与数据库设计、测试报告、部署文档、用户手册、核心开发资产、参考文献

## 第三方数据

`commonsenseqa/`、`strategyqa/` 为公开学术评测数据集（CommonsenseQA、StrategyQA），版权归原发布方，仅用于本项目的复现实验，请遵循各自原始许可。
