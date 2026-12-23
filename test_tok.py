from transformers import AutoTokenizer
import sys

tokenizer = AutoTokenizer.from_pretrained("Qwen2.5-7B-Instruct", trust_remote_code=True)
prompt = "<|im_start|>user\ntest<|im_end|>\n<|im_start|>assistant\n"
tokens = tokenizer.encode(prompt)
print(tokens)
print([tokenizer.decode([t]) for t in tokens])
