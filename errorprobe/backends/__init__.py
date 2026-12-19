"""Chat-completion backend factory (OpenAI API, vLLM, HuggingFace, Dummy)."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ChatBackend(Protocol):
    prefers_streaming: bool
    request_params: dict

    def generate(self, message_lists: list[list[dict]]) -> list[str]: ...


def get_backend(kind: str, **kwargs) -> ChatBackend:
    if kind == "openai":
        from .openai_api import OpenAIBackend
        return OpenAIBackend(**kwargs)
    if kind == "vllm":
        from .vllm import VllmBackend
        return VllmBackend(**kwargs)
    if kind == "hf":
        from .hf import HFBackend
        return HFBackend(**kwargs)
    if kind == "dummy":
        from .dummy import DummyBackend
        return DummyBackend(**kwargs)
    raise ValueError(f"Unknown backend {kind!r} (expected one of: openai, vllm, hf, dummy)")
