import re

with open("memory_manager.py", "r", encoding="utf-8") as f:
    content = f.read()

# Make sure we add truncation logic if not present
old = r"""        try:
            return SentenceTransformer(
                model_name_or_path,
                device=device,
                local_files_only=(self.config.force_offline_embedding or is_local_model),
            )
        except Exception as exc:"""

new = r"""        try:
            model = SentenceTransformer(
                model_name_or_path,
                device=device,
                local_files_only=(self.config.force_offline_embedding or is_local_model),
            )
            model.max_seq_length = 512
            return model
        except Exception as exc:"""

if old in content:
    content = content.replace(old, new)
    with open("memory_manager.py", "w", encoding="utf-8") as f:
        f.write(content)
    print("Patched memory_manager.py successfully.")
else:
    print("Could not find the target block.")

