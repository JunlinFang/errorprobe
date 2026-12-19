"""Local-checkpoint backend via HuggingFace Transformers (no vLLM required).

Compatible with Qwen3.5-9B, DeepSeek-R1-Distill-Llama-8B, and any causal LM
with a chat template. Handles ``enable_thinking``, ``truncate_prompt_tokens``,
``temperature``, ``top_p``, ``max_gen_tokens``, and optional corrected
``tokenizer`` overrides cleanly on a single GPU.
"""
from __future__ import annotations

from typing import Any


class HFBackend:
    """Single-GPU chat-generation backend powered by ``transformers``."""

    prefers_streaming = False

    def __init__(
        self,
        model_path: str,
        *,
        tokenizer: str | None = None,
        dtype: str = "bfloat16",
        seed: int = 0,
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_gen_tokens: int = 2048,
        enable_thinking: bool = False,
        max_model_len: int | None = None,
        truncate_prompt_tokens: int | None = None,
        **_ignored: Any,
    ) -> None:
        import sys
        # Guard against Triton < 3.3 MLIR LinearLayout crash in flash-linear-attention
        # (fla) kernels on Qwen3.5 architectures; cleanly falls back to PyTorch ops.
        try:
            import triton
            _ver = tuple(int(x) for x in triton.__version__.split(".")[:2])
            if _ver < (3, 3):
                for _mod in ("fla", "fla.ops", "fla.ops.gated_delta_rule", "fla.modules"):
                    sys.modules.setdefault(_mod, None)
        except Exception:
            pass

        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_gen_tokens = int(max_gen_tokens)
        self.seed = int(seed)
        self.max_model_len = max_model_len
        self.truncate_prompt_tokens = truncate_prompt_tokens

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
            "auto": "auto",
        }
        torch_dtype = dtype_map.get(dtype, torch.bfloat16)

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self._template_kwargs: dict[str, Any] = {}
        if getattr(cfg, "model_type", None) in ("qwen3_5", "qwen3"):
            self._template_kwargs["enable_thinking"] = bool(enable_thinking)

        tok_src = tokenizer or model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

        self.request_params = {
            "backend": "hf",
            "model_path": model_path,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_gen_tokens,
            "seed": self.seed,
            "dtype": dtype,
            "enable_thinking": bool(enable_thinking),
            "max_model_len": max_model_len,
            "truncate_prompt_tokens": truncate_prompt_tokens,
        }

    def _format_prompt(self, messages: list[dict]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **self._template_kwargs,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate(self, message_lists: list[list[dict]]) -> list[str]:
        import torch

        if not message_lists:
            return []

        max_prompt = self.truncate_prompt_tokens
        if max_prompt is None and self.max_model_len is not None:
            max_prompt = max(512, self.max_model_len - self.max_gen_tokens)

        do_sample = self.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_gen_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p

        outputs: list[str] = []
        # Process one prompt at a time to keep VRAM low and avoid padding artifacts
        # on long heterogeneous trajectory prompts (10k-16k tokens).
        for idx, msgs in enumerate(message_lists):
            text = self._format_prompt(msgs)
            ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if max_prompt is not None and ids.shape[1] > max_prompt:
                ids = ids[:, -max_prompt:]
            ids = ids.to(self.device)
            if do_sample:
                torch.manual_seed(self.seed + idx)
            with torch.inference_mode():
                out = self.model.generate(input_ids=ids, **gen_kwargs)
            new_tokens = out[0, ids.shape[1]:]
            outputs.append(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
        return outputs
