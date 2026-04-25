"""Mistral architecture mapping."""
from gguf_inspector.arch.llama import LlamaMapping


class MistralMapping(LlamaMapping):
    """Mistral uses the same tensor naming as LLaMA."""
