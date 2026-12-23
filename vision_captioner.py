from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib import error as urlerror
from urllib import request as urlrequest


@dataclass
class VisionCaptionerConfig:
    """Qwen3-VL 图像描述配置。"""

    model_name_or_path: str = "/usrhome/junrong/agent-sys/Qwen3-VL-8B-Instruct-4bit-GPTQ"
    max_new_tokens: int = 256
    temperature: float = 0.2
    top_p: float = 0.9
    backend: str = "auto"  # auto | transformers | vllm
    vllm_base_url: str = "http://127.0.0.1:3001/v1"
    vllm_model_name: str = "Qwen3-VL-8B-Instruct-4bit-GPTQ"


class VisionCaptioner:
    """
    视觉桥接器：将图片转换为文本描述，供 QRR 的文本主循环复用。

    设计目标：
    - 懒加载，不影响纯文本流程启动速度。
    - 优先使用 Qwen3-VL 官方推荐的 chat-template 调用方式。
    - 若环境版本差异导致调用失败，提供可读错误信息。
    """

    def __init__(self, config: Optional[VisionCaptionerConfig] = None):
        self.config = config or VisionCaptionerConfig()
        self._model: Optional[Any] = None
        self._processor: Optional[Any] = None

    def _lazy_load(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        try:
            from transformers import AutoProcessor
            import transformers
        except Exception as exc:  # pragma: no cover - import path depends on env
            raise RuntimeError(
                "无法导入 transformers.AutoProcessor，请先在 agent 环境安装/升级 transformers。"
            ) from exc

        # Qwen3-VL 需要较新的 transformers 版本；旧版本会报 model_type=qwen3_vl 不识别。
        version = getattr(transformers, "__version__", "unknown")

        model_class = None
        model_import_error: Optional[Exception] = None
        try:
            from transformers import Qwen3VLForConditionalGeneration

            model_class = Qwen3VLForConditionalGeneration
        except Exception as exc:
            model_import_error = exc

        if model_class is None:
            try:
                from transformers import AutoModelForVision2Seq

                model_class = AutoModelForVision2Seq
            except Exception as exc:
                raise RuntimeError(
                    "当前 transformers 版本不支持 Qwen3-VL 推理。"
                    "请升级到支持 Qwen3VLForConditionalGeneration 的版本（例如源码安装最新版 transformers）。"
                ) from (model_import_error or exc)

        self._processor = AutoProcessor.from_pretrained(
            self.config.model_name_or_path,
            trust_remote_code=True,
        )
        self._model = model_class.from_pretrained(
            self.config.model_name_or_path,
            device_map="auto",
            trust_remote_code=True,
        )

        if self._model is None or self._processor is None:
            raise RuntimeError(
                f"Qwen3-VL 加载失败（transformers={version}）。"
                "请升级 transformers 或改用 vLLM 后端。"
            )

    @staticmethod
    def _guess_mime(path_obj: Path) -> str:
        ext = path_obj.suffix.lower()
        if ext in {".jpg", ".jpeg"}:
            return "image/jpeg"
        if ext == ".png":
            return "image/png"
        if ext == ".webp":
            return "image/webp"
        return "application/octet-stream"

    def _describe_with_transformers(self, image_path: str, question_hint: str = "") -> str:
        path_obj = Path(image_path)
        self._lazy_load()
        assert self._model is not None and self._processor is not None

        hint = (question_hint or "").strip()
        ask_text = (
            "请详细描述这张图片中与用户问题最相关的信息。"
            "要求：1) 客观描述可见事实；2) 若图片存在不确定信息需明确说明；"
            "3) 优先提取与用户问题直接相关的细节。"
        )
        if hint:
            ask_text += f"\n用户问题：{hint}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(path_obj)},
                    {"type": "text", "text": ask_text},
                ],
            }
        ]

        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        if hasattr(inputs, "to"):
            inputs = inputs.to(self._model.device)

        generated_ids = self._model.generate(
            **inputs,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            do_sample=False,
        )

        input_ids = inputs["input_ids"]
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(input_ids, generated_ids)
        ]
        output_text = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return (output_text[0] if output_text else "").strip()

    def _describe_with_vllm(self, image_path: str, question_hint: str = "") -> str:
        path_obj = Path(image_path)
        mime = self._guess_mime(path_obj)
        b64 = base64.b64encode(path_obj.read_bytes()).decode("utf-8")
        image_url = f"data:{mime};base64,{b64}"

        hint = (question_hint or "").strip()
        ask_text = (
            "请详细描述这张图片中与用户问题最相关的信息。"
            "要求：1) 客观描述可见事实；2) 若图片存在不确定信息需明确说明；"
            "3) 优先提取与用户问题直接相关的细节。"
        )
        if hint:
            ask_text += f"\n用户问题：{hint}"

        payload = {
            "model": self.config.vllm_model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ask_text},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_new_tokens,
        }

        base_url = self.config.vllm_base_url.rstrip("/")

        # 先做一次轻量健康探测，提前给出更明确的错误原因。
        models_url = base_url + "/models"
        try:
            with urlrequest.urlopen(models_url, timeout=8) as resp:
                models_body = resp.read().decode("utf-8")
            model_payload = json.loads(models_body)
            model_items = model_payload.get("data", []) if isinstance(model_payload, dict) else []
            served_names = {
                str(item.get("id", "")).strip() for item in model_items if isinstance(item, dict)
            }
            if served_names and self.config.vllm_model_name not in served_names:
                raise RuntimeError(
                    f"vLLM 已启动，但模型名不匹配：当前配置={self.config.vllm_model_name}，"
                    f"服务端可用模型={sorted(x for x in served_names if x)}"
                )
        except urlerror.URLError as exc:
            raise RuntimeError(
                "无法连接 vLLM 服务。请先启动 vLLM，或改用 --vl-backend transformers。"
                f" 目标地址：{base_url}"
            ) from exc

        url = base_url + "/chat/completions"
        req = urlrequest.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8")
        except urlerror.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")
            except Exception:
                err_body = ""
            raise RuntimeError(
                f"vLLM 调用失败（HTTP {exc.code}）。"
                f" 响应：{err_body[:500]}"
            ) from exc
        parsed = json.loads(body)
        choices = parsed.get("choices", [])
        if not choices:
            raise RuntimeError(f"vLLM 返回为空: {body[:500]}")
        content = (choices[0].get("message") or {}).get("content", "")
        return str(content).strip()

    def describe_image(self, image_path: str, question_hint: str = "") -> str:
        """对图片进行定向描述，输出可注入 QRR 的上下文文本。"""
        path_obj = Path(image_path)
        if not path_obj.exists() or not path_obj.is_file():
            raise FileNotFoundError(f"图片文件不存在: {image_path}")

        backend = (self.config.backend or "auto").strip().lower()
        last_error: Optional[Exception] = None

        if backend in {"transformers", "auto"}:
            try:
                desc = self._describe_with_transformers(image_path=image_path, question_hint=question_hint)
                if desc:
                    return desc
            except Exception as exc:
                last_error = exc
                if backend == "transformers":
                    raise

        if backend in {"vllm", "auto"}:
            try:
                desc = self._describe_with_vllm(image_path=image_path, question_hint=question_hint)
                if desc:
                    return desc
            except Exception as exc:
                last_error = exc

        if last_error is not None:
            raise RuntimeError(
                "图片描述失败：transformers 后端与 vLLM 后端均不可用。"
                "若使用本地 Qwen3-VL GPTQ，建议先启动 vLLM 服务，"
                "或升级 transformers 到支持 qwen3_vl 的版本。"
                f"最后错误：{type(last_error).__name__}: {last_error}"
            ) from last_error

        desc = ""
        if not desc:
            raise RuntimeError("Qwen3-VL 未返回有效图像描述文本。")
        return desc
