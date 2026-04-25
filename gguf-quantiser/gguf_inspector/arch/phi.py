"""Phi-3 architecture mapping."""
from gguf_inspector.arch.llama import LlamaMapping


class PhiMapping(LlamaMapping):
    """Phi-3 uses the same tensor naming as LLaMA."""
