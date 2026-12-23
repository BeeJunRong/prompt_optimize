def to_chatml(prompt: str) -> str:
    """Wraps a prompt into Qwen-compatible ChatML format."""
    # Split out the system prompt if needed, or just treat everything as user prompt.
    # treating everything as user message often works fine for instructions.
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
