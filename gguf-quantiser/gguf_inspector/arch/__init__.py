"""Architecture mapping registry."""
from __future__ import annotations

from typing import Type

from gguf_inspector.arch.base import ArchMapping
from gguf_inspector.arch.llama import LlamaMapping
from gguf_inspector.arch.mistral import MistralMapping
from gguf_inspector.arch.qwen import QwenMapping
from gguf_inspector.arch.phi import PhiMapping
from gguf_inspector.arch.gemma import GemmaMapping


def get_arch_mapping(arch_name: str) -> ArchMapping:
    """
    Return the appropriate ArchMapping for a given architecture string.
    Falls back to LLaMA if unknown.
    """
    registry: dict[str, Type[ArchMapping]] = {
        "llama": LlamaMapping,
        "mistral": MistralMapping,
        "qwen2": QwenMapping,
        "qwen": QwenMapping,
        "phi3": PhiMapping,
        "phi": PhiMapping,
        "gemma": GemmaMapping,
        "gemma2": GemmaMapping,
        "gemma4": GemmaMapping,
    }
    mapping_cls = registry.get(arch_name.lower(), LlamaMapping)
    return mapping_cls()
