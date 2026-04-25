"""Qwen2 architecture mapping."""
from gguf_inspector.arch.llama import LlamaMapping


class QwenMapping(LlamaMapping):
    """Qwen2 uses the same tensor naming as LLaMA."""
