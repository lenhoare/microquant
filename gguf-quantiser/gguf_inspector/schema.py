"""
Extended YAML schema for fine-grained GGUF quantization and inference control.
Supports per-tensor, per-layer, per-head granularity plus llama.cpp runtime params.
"""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class QuantType(StrEnum):
    """All supported GGML quantization types."""
    F32 = "F32"
    F16 = "F16"
    BF16 = "BF16"
    Q2_K = "Q2_K"
    Q3_K = "Q3_K"
    Q3_K_S = "Q3_K_S"
    Q3_K_M = "Q3_K_M"
    Q3_K_L = "Q3_K_L"
    Q4_0 = "Q4_0"
    Q4_1 = "Q4_1"
    Q4_K = "Q4_K"
    Q4_K_S = "Q4_K_S"
    Q4_K_M = "Q4_K_M"
    Q5_0 = "Q5_0"
    Q5_1 = "Q5_1"
    Q5_K = "Q5_K"
    Q5_K_S = "Q5_K_S"
    Q5_K_M = "Q5_K_M"
    Q6_K = "Q6_K"
    Q8_0 = "Q8_0"
    Q8_1 = "Q8_1"
    Q8_K = "Q8_K"
    IQ1_S = "IQ1_S"
    IQ1_M = "IQ1_M"
    IQ2_XXS = "IQ2_XXS"
    IQ2_XS = "IQ2_XS"
    IQ2_S = "IQ2_S"
    IQ2_M = "IQ2_M"
    IQ3_XXS = "IQ3_XXS"
    IQ3_XS = "IQ3_XS"
    IQ3_S = "IQ3_S"
    IQ3_M = "IQ3_M"
    IQ4_NL = "IQ4_NL"
    IQ4_XS = "IQ4_XS"
    TQ1_0 = "TQ1_0"
    TQ2_0 = "TQ2_0"
    TURBO2_0 = "TURBO2_0"
    TURBO3_0 = "TURBO3_0"
    TURBO4_0 = "TURBO4_0"
    TQ3_1S = "TQ3_1S"
    TQ4_1S = "TQ4_1S"
    MXFP4 = "MXFP4"
    NVFP4 = "NVFP4"
    Q1_0 = "Q1_0"


class RopeScalingType(StrEnum):
    UNSPECIFIED = "unspecified"
    NONE = "none"
    LINEAR = "linear"
    YARN = "yarn"
    LONGROPE = "longrope"


class PoolingType(StrEnum):
    UNSPECIFIED = "unspecified"
    NONE = "none"
    MEAN = "mean"
    CLS = "cls"
    LAST = "last"
    RANK = "rank"


class AttentionType(StrEnum):
    UNSPECIFIED = "unspecified"
    CAUSAL = "causal"
    NON_CAUSAL = "non_causal"


class FlashAttnType(StrEnum):
    AUTO = "auto"
    DISABLED = "disabled"
    ENABLED = "enabled"


class SplitMode(StrEnum):
    NONE = "none"
    LAYER = "layer"
    ROW = "row"
    TENSOR = "tensor"


class DeviceType(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"


# ---------------------------------------------------------------------------
# Quantization defaults
# ---------------------------------------------------------------------------

class QuantDefaults(BaseModel):
    """Default quantization types for each logical tensor role."""
    attention_q: QuantType = QuantType.Q4_K_M
    attention_k: QuantType = QuantType.Q4_K_M
    attention_v: QuantType = QuantType.Q4_K_M
    attention_output: QuantType = QuantType.Q4_K_M
    ffn_gate: QuantType = QuantType.Q4_K_M
    ffn_up: QuantType = QuantType.Q4_K_M
    ffn_down: QuantType = QuantType.Q4_K_M
    ffn_expert_gate: QuantType | None = None
    ffn_expert_up: QuantType | None = None
    ffn_expert_down: QuantType | None = None
    embed_tokens: QuantType = QuantType.Q8_0
    output_norm: QuantType = QuantType.F32
    output_weight: QuantType = QuantType.Q6_K
    # Modern architectures
    attention_norm: QuantType | None = None
    attention_q_norm: QuantType | None = None
    attention_k_norm: QuantType | None = None
    ffn_norm: QuantType | None = None
    post_attention_norm: QuantType | None = None
    post_ffw_norm: QuantType | None = None
    post_norm: QuantType | None = None
    inp_gate: QuantType | None = None
    proj: QuantType | None = None
    layer_output_scale: QuantType | None = None
    per_layer_model_proj: QuantType | None = None
    per_layer_proj_norm: QuantType | None = None
    per_layer_token_embd: QuantType | None = None
    rope_freqs: QuantType | None = None


# ---------------------------------------------------------------------------
# Per-head / per-expert granularity
# ---------------------------------------------------------------------------

class AttentionHeadConfig(BaseModel):
    """Per-head quantization overrides within a layer."""
    head_index: int = Field(..., ge=0)
    quant: QuantType | None = None
    device: DeviceType = DeviceType.AUTO


class ExpertConfig(BaseModel):
    """Per-expert quantization overrides within a MoE layer."""
    expert_index: int = Field(..., ge=0)
    gate: QuantType | None = None
    up: QuantType | None = None
    down: QuantType | None = None
    device: DeviceType = DeviceType.AUTO


# ---------------------------------------------------------------------------
# Per-layer config
# ---------------------------------------------------------------------------

class LayerConfig(BaseModel):
    """Quantization settings for one transformer layer."""
    index: int = Field(..., ge=0)
    # Attention
    attention_q: QuantType | None = None
    attention_k: QuantType | None = None
    attention_v: QuantType | None = None
    attention_output: QuantType | None = None
    # Modern arch extras
    attention_norm: QuantType | None = None
    attention_q_norm: QuantType | None = None
    attention_k_norm: QuantType | None = None
    ffn_norm: QuantType | None = None
    post_attention_norm: QuantType | None = None
    post_ffw_norm: QuantType | None = None
    post_norm: QuantType | None = None
    inp_gate: QuantType | None = None
    proj: QuantType | None = None
    layer_output_scale: QuantType | None = None
    # FFN
    ffn_gate: QuantType | None = None
    ffn_up: QuantType | None = None
    ffn_down: QuantType | None = None
    # MoE (optional)
    ffn_expert_gate: QuantType | None = None
    ffn_expert_up: QuantType | None = None
    ffn_expert_down: QuantType | None = None
    # Granular overrides
    attention_q_heads: list[AttentionHeadConfig] | None = None
    attention_k_heads: list[AttentionHeadConfig] | None = None
    attention_v_heads: list[AttentionHeadConfig] | None = None
    attention_output_heads: list[AttentionHeadConfig] | None = None
    ffn_experts: list[ExpertConfig] | None = None
    # Device placement for this entire layer (overrides global)
    device: DeviceType | None = None

    @model_validator(mode="after")
    def check_heads(self):
        for field_name in ["attention_q_heads", "attention_k_heads",
                            "attention_v_heads", "attention_output_heads"]:
            val = getattr(self, field_name)
            if val is not None:
                indices = [h.head_index for h in val]
                if len(indices) != len(set(indices)):
                    raise ValueError(f"Duplicate head indices in {field_name}")
        if self.ffn_experts is not None:
            indices = [e.expert_index for e in self.ffn_experts]
            if len(indices) != len(set(indices)):
                raise ValueError("Duplicate expert indices in ffn_experts")
        return self


# ---------------------------------------------------------------------------
# Exact tensor overrides
# ---------------------------------------------------------------------------

class TensorOverride(BaseModel):
    """Override a specific tensor by exact name or glob pattern."""
    pattern: str
    quant: QuantType | None = None
    device: DeviceType = DeviceType.AUTO
    comment: str | None = None


# ---------------------------------------------------------------------------
# KV Cache configuration
# ---------------------------------------------------------------------------

class KVCacheConfig(BaseModel):
    """Fine-grained KV cache control."""
    # Where to store the KV cache
    device: DeviceType = DeviceType.AUTO
    # Quantization types for K and V caches (TurboQuant types supported)
    type_k: QuantType = QuantType.F16
    type_v: QuantType = QuantType.F16
    # Offload KQV ops to GPU (llama.cpp offload_kqv)
    offload_kqv: bool = True
    # Use unified KV buffer across sequences (llama.cpp kv_unified)
    unified: bool = True
    # Full-size SWA cache
    swa_full: bool = True
    # Context length override (0 = use model default)
    n_ctx: int = Field(default=0, ge=0)
    # Batch sizes
    n_batch: int = Field(default=2048, ge=1)
    n_ubatch: int = Field(default=512, ge=1)
    # Max sequences
    n_seq_max: int = Field(default=1, ge=1)


# ---------------------------------------------------------------------------
# Device / placement configuration
# ---------------------------------------------------------------------------

class DeviceConfig(BaseModel):
    """Model loading and device placement."""
    # Number of layers to store in VRAM (-1 = all)
    n_gpu_layers: int = -1
    # Multi-GPU split mode
    split_mode: SplitMode = SplitMode.LAYER
    # Main GPU index
    main_gpu: int = 0
    # Per-GPU layer/row proportions (must sum to 1.0 if provided)
    tensor_split: list[float] | None = None
    # Use mmap
    use_mmap: bool = True
    # Lock model in RAM
    use_mlock: bool = False
    # Direct IO
    use_direct_io: bool = False
    # Check tensors on load
    check_tensors: bool = False

    @field_validator("tensor_split")
    @classmethod
    def check_split(cls, v):
        if v is not None and len(v) > 0:
            total = sum(v)
            if abs(total - 1.0) > 0.001:
                raise ValueError("tensor_split must sum to 1.0")
        return v


# ---------------------------------------------------------------------------
# TurboQuant-specific settings
# ---------------------------------------------------------------------------

class TurboQuantConfig(BaseModel):
    """TurboQuant fork specific settings."""
    # Enable TurboQuant KV cache compression
    enable_turbo_kv: bool = False
    # TurboQuant KV type (TURBO2_0, TURBO3_0, TURBO4_0)
    turbo_kv_type: QuantType | None = None
    # Weight quantization using TQ series
    weight_quant: QuantType | None = None
    # Importance matrix file path (for guided quantization)
    imatrix_file: str | None = None
    # Importance dataset name
    imatrix_dataset: str | None = None
    # Block size for TQ quantization (default 32)
    tq_block_size: int = Field(default=32, ge=1)


# ---------------------------------------------------------------------------
# RoPE / context overrides
# ---------------------------------------------------------------------------

class RoPEConfig(BaseModel):
    """RoPE parameter overrides."""
    scaling_type: RopeScalingType = RopeScalingType.UNSPECIFIED
    freq_base: float = 0.0
    freq_scale: float = 0.0
    yarn_ext_factor: float = -1.0
    yarn_attn_factor: float = 1.0
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    yarn_orig_ctx: int = 0


# ---------------------------------------------------------------------------
# Top-level model metadata
# ---------------------------------------------------------------------------

class ModelInfo(BaseModel):
    """Basic model identification."""
    path: str
    arch: str
    num_layers: int = Field(..., ge=1)
    context_length: int = Field(default=0, ge=0)
    embedding_length: int = Field(default=0, ge=0)
    head_count: int = Field(default=0, ge=0)
    head_count_kv: int = Field(default=0, ge=0)
    block_count: int = Field(default=0, ge=0)


# ---------------------------------------------------------------------------
# Full config
# ---------------------------------------------------------------------------

class QuantConfig(BaseModel):
    """
    Complete quantization and inference configuration for a GGUF model.
    Designed for maximum granularity to optimise limited VRAM usage.
    """
    model: ModelInfo
    defaults: QuantDefaults = Field(default_factory=QuantDefaults)
    layers: list[LayerConfig]
    tensor_overrides: list[TensorOverride] = Field(default_factory=list)
    kv_cache: KVCacheConfig = Field(default_factory=KVCacheConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    turboquant: TurboQuantConfig = Field(default_factory=TurboQuantConfig)
    rope: RoPEConfig = Field(default_factory=RoPEConfig)
    # Extra llama.cpp context params
    flash_attention: FlashAttnType = FlashAttnType.AUTO
    attention_type: AttentionType = AttentionType.UNSPECIFIED
    pooling_type: PoolingType = PoolingType.UNSPECIFIED
    # Threading
    n_threads: int = Field(default=-1, ge=-1)
    n_threads_batch: int = Field(default=-1, ge=-1)
    # Metadata
    generated_by: str = "gguf-inspector"
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    version: str = "1.0.0"
    comment: str | None = None

    @model_validator(mode="after")
    def check_layer_count(self):
        expected = self.model.num_layers
        actual = len(self.layers)
        if actual != expected:
            raise ValueError(
                f"Expected {expected} layers, got {actual}"
            )
        # Verify indices are sequential
        for i, layer in enumerate(self.layers):
            if layer.index != i:
                raise ValueError(
                    f"Layer at position {i} has index {layer.index}, expected {i}"
                )
        return self
