"""Architecture-agnostic base class for mapping GGUF tensor names to roles."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class TensorRole:
    layer_index: int | None  # None for non-layer tensors
    role_name: str
    # Original tensor name for reference
    tensor_name: str


class ArchMapping(ABC):
    """Maps GGUF tensor names to logical roles."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Architecture name."""

    @abstractmethod
    def tensor_to_role(self, tensor_name: str) -> TensorRole | None:
        """
        Return role info for a tensor name, or None if unmapped.
        """

    def iter_layer_roles(self, layer_idx: int) -> Iterator[tuple[str, str]]:
        """
        Yield (pattern, role_name) for all tensors in a given layer.
        Pattern uses str.format with {layer} placeholder.
        """
        # Default implementation; subclasses may override
        return iter([])

    @abstractmethod
    def get_all_layer_patterns(self) -> dict[str, str]:
        """
        Return mapping of role_name -> tensor pattern for layer tensors.
        Pattern uses {layer} placeholder.
        """

    @abstractmethod
    def get_global_patterns(self) -> dict[str, str]:
        """
        Return mapping of role_name -> tensor pattern for non-layer tensors.
        """


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _parse_blk_tensor(tensor_name: str) -> tuple[int, str] | None:
    """Parse 'blk.N.suffix' -> (N, suffix)."""
    if not tensor_name.startswith("blk."):
        return None
    parts = tensor_name.split(".")
    if len(parts) < 3:
        return None
    try:
        layer_idx = int(parts[1])
    except ValueError:
        return None
    suffix = ".".join(parts[2:])
    return layer_idx, suffix


class StandardBlkMapping(ArchMapping):
    """
    Standard blk.N.* mapping used by most architectures.
    Subclasses define their pattern tables.
    """

    _layer_patterns: dict[str, str]
    _global_patterns: dict[str, str]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Ensure subclasses define their tables
        if "_layer_patterns" not in cls.__dict__:
            cls._layer_patterns = {}
        if "_global_patterns" not in cls.__dict__:
            cls._global_patterns = {}

    @property
    def name(self) -> str:
        return self.__class__.__name__.lower().replace("mapping", "")

    def tensor_to_role(self, tensor_name: str) -> TensorRole | None:
        parsed = _parse_blk_tensor(tensor_name)
        if parsed is not None:
            layer_idx, suffix = parsed
            for role, pattern in self._layer_patterns.items():
                # pattern is e.g. "attn_q.weight"
                if suffix == pattern:
                    return TensorRole(layer_idx, role, tensor_name)
            return None  # unmapped layer tensor
        # Global tensors
        for role, pattern in self._global_patterns.items():
            if tensor_name == pattern:
                return TensorRole(None, role, tensor_name)
        return None

    def get_all_layer_patterns(self) -> dict[str, str]:
        return dict(self._layer_patterns)

    def get_global_patterns(self) -> dict[str, str]:
        return dict(self._global_patterns)

    def iter_layer_roles(self, layer_idx: int) -> Iterator[tuple[str, str]]:
        for role, pattern in self._layer_patterns.items():
            yield pattern.format(layer=layer_idx), role
