"""Read GGUF metadata and tensor info without loading weights."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gguf import GGUFReader
from gguf.constants import GGMLQuantizationType

from gguf_inspector.arch.base import ArchMapping

logger = logging.getLogger(__name__)


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    quant_type: GGMLQuantizationType
    n_elements: int
    n_bytes: int
    role: str | None = None
    layer_index: int | None = None


@dataclass
class GGUFInfo:
    path: Path
    architecture: str
    num_layers: int
    num_tensors: int
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    # Mapped vs unmapped summary
    mapped_count: int = 0
    unmapped_names: list[str] = field(default_factory=list)


def _safe_read_field(field) -> Any:
    """Best-effort extraction of a GGUF metadata field value."""
    if field is None:
        return None
    try:
        # For scalar strings
        if field.types and field.types[0].name == "STRING":
            raw = field.parts[-1]
            if isinstance(raw, bytes):
                return raw.decode("utf-8", errors="replace")
            if hasattr(raw, "tobytes"):
                return raw.tobytes().decode("utf-8", errors="replace")
            return str(raw)
        # For arrays
        if field.types and field.types[0].name == "ARRAY":
            # attempt to flatten simple arrays
            out = []
            for idx in field.data:
                part = field.parts[idx]
                if isinstance(part, bytes):
                    out.append(part.decode("utf-8", errors="replace"))
                elif hasattr(part, "tobytes"):
                    out.append(part.tobytes().decode("utf-8", errors="replace"))
                else:
                    val = part.tolist()
                    out.extend(val if isinstance(val, list) else [val])
            return out
        # Scalar numeric / bool
        raw = field.parts[-1]
        if hasattr(raw, "tolist"):
            val = raw.tolist()
            return val[0] if isinstance(val, list) else val
        return raw
    except Exception as exc:
        logger.debug("Failed to read field: %s", exc)
        return None


def read_gguf(path: Path, arch_mapping: ArchMapping | None = None) -> GGUFInfo:
    """Inspect a GGUF file and return structured metadata + tensor info."""
    reader = GGUFReader(str(path), mode="r")

    # ---- Metadata ---------------------------------------------------------
    arch_field = reader.fields.get("general.architecture")
    architecture = "unknown"
    if arch_field is not None:
        architecture = _safe_read_field(arch_field) or "unknown"

    # Try architecture-specific layer count key first
    block_count = None
    for key in [f"{architecture}.block_count", "llama.block_count", "general.block_count"]:
        field_val = reader.fields.get(key)
        if field_val is not None:
            block_count = _safe_read_field(field_val)
            if block_count is not None:
                break

    if block_count is None:
        # Infer from max blk.N layer index
        max_layer = -1
        for t in reader.tensors:
            if t.name.startswith("blk."):
                try:
                    layer_idx = int(t.name.split(".")[1])
                    max_layer = max(max_layer, layer_idx)
                except (ValueError, IndexError):
                    pass
        block_count = max_layer + 1 if max_layer >= 0 else 0

    metadata: dict[str, Any] = {}
    for key, field_val in reader.fields.items():
        if key.startswith("GGUF.") or key.startswith("tokenizer.ggml.tokens"):
            continue
        metadata[key] = _safe_read_field(field_val)

    # ---- Tensors ----------------------------------------------------------
    tensors: list[TensorInfo] = []
    mapped_count = 0
    unmapped_names: list[str] = []

    for t in reader.tensors:
        info = TensorInfo(
            name=t.name,
            shape=tuple(int(x) for x in t.shape.tolist()),
            quant_type=t.tensor_type,
            n_elements=int(t.n_elements),
            n_bytes=int(t.n_bytes),
        )
        if arch_mapping is not None:
            role = arch_mapping.tensor_to_role(t.name)
            if role is not None:
                info.role = role.role_name
                info.layer_index = role.layer_index
                mapped_count += 1
            else:
                unmapped_names.append(t.name)
        tensors.append(info)

    return GGUFInfo(
        path=path,
        architecture=architecture,
        num_layers=int(block_count) if block_count is not None else 0,
        num_tensors=len(reader.tensors),
        metadata=metadata,
        tensors=tensors,
        mapped_count=mapped_count,
        unmapped_names=unmapped_names,
    )
