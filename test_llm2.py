import torch
import traceback
from model_loader import build_langchain_llm, ModelLoaderConfig
from format_utils import to_chatml

cfg = ModelLoaderConfig(model_name_or_path="Qwen2.5-7B-Instruct", context_window=20)
try:
    llm = build_langchain_llm(cfg)
    prompt = "你是一个题型抽象助手。\n请将下述具体题目抽象成一个可复用的逻辑范式。\n" * 10
    res = llm.invoke(to_chatml(prompt))
    print("SUCCESS")
except Exception as e:
    traceback.print_exc()
