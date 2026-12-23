from model_loader import build_langchain_llm, ModelLoaderConfig
from format_utils import to_chatml

cfg = ModelLoaderConfig(
    model_name_or_path="Qwen2.5-7B-Instruct",
    use_4bit=True,
    max_new_tokens=64,
    temperature=0.2,
    preferred_cuda_index=0,
)
llm = build_langchain_llm(cfg)
abstract_prompt = (
    "你是一个题型抽象助手。\n"
    "请将下述具体题目抽象成一个可复用的逻辑范式。\n"
    "要求：\n"
    "1. 丢弃具体实体名称；\n"
    "2. 只保留题目结构、关系类型与求解目标；\n"
    "3. 输出长度不超过20个字；\n"
    "4. 直接输出抽象短语，不要解释。\n\n"
    f"题目：测试题目\n"
    "抽象范式："
)
print("Invoking...")
try:
    print(llm.invoke(to_chatml(abstract_prompt)))
except Exception as e:
    import traceback
    traceback.print_exc()

