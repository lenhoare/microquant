# Project Spec: GGUF Mixed-Quantisation Converter

## Overview

A Python CLI tool that reads a source GGUF file and a YAML quantisation config
(produced by `gguf-inspect`) and writes a new GGUF file with each tensor quantised
to the type specified in the config. The output is a standard, unmodified GGUF that
works with any llama.cpp-compatible inference runtime — no changes to llama.cpp
required.

The tool supports any quantisation direction: upquanting (e.g. Q4 → Q8), downquanting
(e.g. Q8 → Q4), or mixed (some layers up, some down). Downquanting from an already-
quantised source incurs a double-quantisation quality penalty and the tool surfaces a
clear warning recommending the user start from a full-precision (F32/F16/BF16) or Q8
base model. The warning is informational only — the conversion proceeds unless the
user explicitly aborts.

---

## Goals

- Read any valid GGUF and re-quantise tensors according to the YAML config.
- Produce a fully valid GGUF output that passes llama.cpp's own loader without
  modification.
- Handle tensors not covered by the YAML config gracefully (copy as-is or apply
  global default, user's choice).
- Warn clearly and specifically when downquanting from a lossy source.
- Be fast: process tensors in parallel where safe, stream output to avoid holding
  the entire model in RAM.
- Provide a dry-run mode that reports what would happen without writing anything.

## Non-Goals

- Does not generate YAML configs (that is `gguf-inspect`'s job).
- Does not run inference or validate output quality.
- Does not support GGUF merging, splitting, or metadata editing.
- Does not implement its own quantisation kernels — delegates entirely to the
  `gguf` + `numpy`/`torch` stack and llama.cpp's own `quantize` logic where needed.

---

## Directory Layout

```
gguf-quantiser/
├── pyproject.toml
├── README.md
├── gguf_inspector/           # Tool 1 (inspector) — separate package
│   └── ...
├── gguf_converter/           # Tool 2 (this tool)
│   ├── __init__.py
│   ├── cli.py                # Entry point: `gguf-convert`
│   ├── loader.py             # GGUF tensor loader (dequant to F32/numpy)
│   ├── quantiser.py          # Re-quantisation dispatch (ggml_type → function)
│   ├── writer.py             # Streaming GGUF writer
│   ├── resolver.py           # Merges YAML config + defaults → per-tensor plan
│   ├── warnings.py           # Quality-loss detection and warning logic
│   └── progress.py           # Rich progress display
└── tests/
    ├── fixtures/             # Small synthetic GGUFs for testing
    ├── test_loader.py
    ├── test_resolver.py
    ├── test_quantiser.py
    ├── test_warnings.py
    └── test_roundtrip.py
```

Both tools live in the same repository. They share nothing at runtime but may share
test fixtures.

---

## CLI Interface

### Command

```
gguf-convert <model.gguf> <config.yaml> [OPTIONS]
```

### Positional Arguments

| Argument | Description |
|---|---|
| `model.gguf` | Source GGUF file (read-only) |
| `config.yaml` | Quantisation config produced by `gguf-inspect` |

### Options

| Flag | Default | Description |
|---|---|---|
| `--output / -o` | `<model>.mixed.gguf` next to source | Output GGUF path |
| `--uncovered` | `keep` | What to do with tensors not in the config: `keep` (copy as-is), `default` (apply config `defaults` block), or `error` (abort) |
| `--force` | false | Skip the downquant quality-loss prompt and proceed |
| `--dry-run` | false | Print the conversion plan, do not write output |
| `--threads / -t` | CPU count | Worker threads for parallel dequant+requant |
| `--overwrite` | false | Overwrite output file if it exists |
| `--verbose / -v` | false | Per-tensor log lines during conversion |

### Examples

```bash
# Standard conversion
gguf-convert ./models/llama-3-8b-q4_k_m.gguf ./models/llama-3-8b-q4_k_m.quant.yaml

# Dry run — see the plan first
gguf-convert ./models/llama-3-8b.gguf ./models/llama-3-8b.quant.yaml --dry-run

# Downquant from Q8 base, skip warning prompt
gguf-convert ./models/llama-3-8b-q8.gguf ./models/my-aggressive.yaml --force

# Treat uncovered tensors as an error (strict mode)
gguf-convert model.gguf config.yaml --uncovered error

# Custom output path, verbose
gguf-convert model.gguf config.yaml -o ./out/mixed.gguf -v
```

---

## Conversion Pipeline

```
Source GGUF
    │
    ▼
[ loader.py ]
  Read tensor metadata
  Identify which tensors need changing
    │
    ▼
[ resolver.py ]
  For each tensor:
    - Map tensor name → (layer_index, role) via arch mapping
    - Look up target quant type from YAML layer override or defaults
    - If tensor not in YAML: apply --uncovered policy
    - Build ConversionPlan (list of TensorOp records)
    │
    ▼
[ warnings.py ]
  Inspect ConversionPlan for quality-loss conditions
  Emit warnings / prompt user if needed
    │
    ▼
[ loader.py + quantiser.py ]  ← parallel worker pool
  For each TensorOp:
    - If source type == target type: pass through (no decode/re-encode)
    - Otherwise: dequant tensor to F32 numpy array
                 requant to target ggml_type
    │
    ▼
[ writer.py ]
  Stream tensors to output GGUF in original tensor order
  Copy all metadata and KV pairs from source verbatim
  Update ggml_type fields for changed tensors
    │
    ▼
Output GGUF
```

---

## Conversion Plan

`resolver.py` produces a `ConversionPlan` before any data is touched. This is the
object that dry-run prints and that warnings inspect.

```python
@dataclass
class TensorOp:
    tensor_name: str
    layer_index: int | None     # None for non-layer tensors
    role: str | None            # None for uncovered tensors
    source_type: str            # e.g. "Q4_K_M"
    target_type: str            # e.g. "Q8_0"
    action: Literal["copy", "upquant", "downquant", "requant"]
    # "requant" = lateral move between types of similar bit-depth
    # "copy"    = source_type == target_type, no work needed

@dataclass
class ConversionPlan:
    source_path: Path
    output_path: Path
    arch: str
    total_tensors: int
    ops: list[TensorOp]

    @property
    def copy_count(self) -> int: ...
    @property
    def upquant_count(self) -> int: ...
    @property
    def downquant_count(self) -> int: ...
    @property
    def requant_count(self) -> int: ...
    @property
    def changed_tensors(self) -> list[TensorOp]: ...
```

---

## Warning System

`warnings.py` analyses the `ConversionPlan` and returns a list of `Warning` objects
before conversion begins. Warnings are tiered:

### Tier 1 — INFO (printed, no prompt)

- Some tensors are being upquanted (larger file, better quality).
- Some tensors are being copied unchanged.

### Tier 2 — WARN (printed, no prompt)

- Output file will be significantly larger than source (>25% size increase).
- Source model already uses iQuant types (IQ*); re-quantising these is lossy.

### Tier 3 — QUALITY LOSS (printed + interactive prompt, skippable with `--force`)

Triggered when **any** tensor is being downquanted AND the source tensor is not
F32/F16/BF16/Q8_0. Specifically:

```
⚠️  QUALITY LOSS WARNING
──────────────────────────────────────────────────────────────────
You are downquanting from an already-lossy source type.

  Source model:  llama-3-8b-q4_k_m.gguf  (Q4_K_M)
  Affected:      248 tensors being requantised to lower precision

  Double-quantisation compounds rounding errors. The output model
  may show measurable perplexity degradation compared to quantising
  from a full-precision base model.

  Recommended: use the original F32/F16 or Q8_0 base model as the
  source, then apply this config to get clean single-pass quantisation.

  Base models are available from the same source as your GGUF, usually
  as a separate *-f16.gguf or *-f32.gguf / *-q8_0.gguf file.

Proceed anyway? [y/N]:
──────────────────────────────────────────────────────────────────
```

The prompt defaults to **N** (abort). `--force` bypasses it entirely.

### Tier 4 — HARD ERROR (always abort, no override)

- Source GGUF is corrupt or unreadable.
- Output path is the same as source path.
- YAML config `model.arch` does not match GGUF `general.architecture`
  (unless `--force` is passed, in which case this downgrades to WARN).

---

## Dry-Run Output

`--dry-run` prints the full conversion plan as a Rich table and then exits without
writing anything. Example:

```
GGUF Mixed-Quant Converter — DRY RUN
Source : ./models/llama-3-8b-q4_k_m.gguf  (Q4_K_M, 32 layers)
Output : ./models/llama-3-8b-q4_k_m.mixed.gguf
Config : ./models/llama-3-8b-q4_k_m.quant.yaml

┌────────────────────────────────────┬───────────┬──────────┬───────────┬────────────┐
│ Tensor                             │ Layer     │ Role     │ Source    │ Target     │
├────────────────────────────────────┼───────────┼──────────┼───────────┼────────────┤
│ blk.0.attn_q.weight                │ 0         │ attn_q   │ Q4_K_M    │ Q8_0    ↑  │
│ blk.0.attn_k.weight                │ 0         │ attn_k   │ Q4_K_M    │ Q8_0    ↑  │
│ blk.0.attn_v.weight                │ 0         │ attn_v   │ Q4_K_M    │ Q8_0    ↑  │
│ blk.1.attn_q.weight                │ 1         │ attn_q   │ Q4_K_M    │ Q4_K_M  =  │
│ blk.16.ffn_down.weight             │ 16        │ ffn_down │ Q4_K_M    │ Q3_K_M  ↓⚠ │
│ token_embd.weight                  │ —         │ embed    │ Q8_0      │ Q8_0    =  │
│ ...                                │           │          │           │            │
└────────────────────────────────────┴───────────┴──────────┴───────────┴────────────┘

Summary
  Total tensors : 291
  Unchanged (=) : 187   (copy, no work)
  Upquant    (↑) :  72
  Downquant  (↓) :  28   ⚠ double-quant quality loss
  Lateral    (~) :   4

Estimated output size: 6.8 GB  (source: 4.7 GB, +44.7%)

⚠ 28 tensors will be downquanted from a lossy source. See warning above.
No files written (dry run).
```

---

## Quantisation Implementation

### Dequantisation

Use the `gguf` Python library's built-in dequantisation to convert any `ggml_type`
to a `float32` numpy array. This covers all Q-types, K-quants, and iQuants.

```python
from gguf import GGUFReader, GGMLQuantizationType, quant_writer

tensor_data_f32 = tensor.data  # gguf lib returns numpy float32 for all types
```

### Requantisation

Re-quantisation from F32 numpy back to a target `ggml_type` is handled by one of
two paths:

**Path A — Pure Python / numpy** (fast, available for all types):
Use the quantisation functions from `gguf.quants`. These are the same routines used
by `convert_hf_to_gguf.py` and produce bit-identical output to the reference C
implementation for most types.

**Path B — llama.cpp `llama-quantize` subprocess** (fallback for iQuant types):
For `IQ*` types that are not yet fully implemented in the Python library, shell out
to `llama-quantize` on a per-tensor basis via a temporary single-tensor GGUF. This
path is slower and only used when Path A is unavailable for the requested type.
A clear message is printed when this fallback activates.

The quantiser module selects Path A by default and falls back to Path B automatically
with a warning. If `llama-quantize` is not on `PATH` and Path B is needed, the
conversion aborts with a helpful install message.

### Thread Safety

Each `TensorOp` is independent. A `ThreadPoolExecutor` processes tensors in parallel:
- Dequant + requant happen in worker threads (CPU-bound, releases GIL via numpy).
- Writing to the output GGUF is serialised (single writer thread, tensors buffered
  in a queue in source-order to preserve GGUF tensor ordering).

---

## GGUF Output Requirements

The output GGUF must be a valid, self-contained file:

- All KV metadata pairs copied verbatim from source (including tokeniser data,
  rope scaling params, context length, etc.).
- Tensor order preserved (same sequence as source).
- `ggml_type` fields updated to reflect actual quantisation of each tensor.
- Tensor data blocks correctly aligned (GGUF requires 32-byte alignment).
- File written with `GGUF_VERSION = 3`.

The writer uses the `gguf.GGUFWriter` class from the official library to ensure
all alignment and format requirements are met without reimplementing them.

---

## Memory Budget

The tool must not require loading the entire model into RAM:

- Tensors are processed one at a time (or in a bounded worker pool of N tensors).
- Dequantised F32 data for a single tensor is at most a few hundred MB for the
  largest weight matrices in 70B+ models.
- The output GGUF is written in a streaming fashion via `GGUFWriter`.
- Default worker count is `min(cpu_count, 4)` to bound peak RAM usage. Users can
  lower it with `--threads 1` on memory-constrained machines.

---

## Progress Display

Powered by `rich`. During conversion:

```
GGUF Mixed-Quant Converter
Source : llama-3-8b-q4_k_m.gguf
Output : llama-3-8b-q4_k_m.mixed.gguf

 Converting tensors ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  187/291  64%  00:01:24
 Current : blk.16.ffn_down.weight  Q4_K_M → Q3_K_M
 ↑ 72 upquant   ↓ 28 downquant ⚠   ~ 4 lateral   = 187 copied
```

On completion:

```
✓ Done in 3m 42s
  Output : ./models/llama-3-8b-q4_k_m.mixed.gguf  (6.81 GB)
  Changed: 104 tensors   Copied: 187 tensors
  ⚠ 28 tensors were downquanted from a lossy source.
    For best quality, re-run from a Q8_0 or F16 base model.
```

---

## Dependencies

```toml
[project]
requires-python = ">=3.10"
dependencies = [
  "gguf>=0.10.0",
  "numpy>=1.26",
  "pyyaml>=6.0",
  "pydantic>=2.0",
  "rich>=13.0",
  "typer>=0.12",
]

[project.optional-dependencies]
torch = ["torch>=2.0"]   # Optional: faster dequant for some types via torch

[project.scripts]
gguf-inspect  = "gguf_inspector.cli:app"
gguf-convert  = "gguf_converter.cli:app"
```

---

## Error Handling

| Condition | Behaviour |
|---|---|
| Source GGUF not found | Exit 1, clear message |
| Config YAML not found | Exit 1, clear message |
| YAML fails schema validation | Exit 1, show validation errors |
| `model.path` in YAML doesn't match CLI arg | Warn and continue (CLI arg takes precedence) |
| `model.arch` mismatch | WARN (or ERROR without `--force`) |
| Output file exists | Prompt (or proceed with `--overwrite`) |
| Output path == source path | Hard error, always abort |
| Tensor dequant fails | Log error for that tensor, abort whole run |
| Requant returns wrong shape | Assert + abort, log tensor name |
| Path B subprocess fails | Abort with message to check `llama-quantize` installation |
| Disk full mid-write | Catch OSError, delete partial output, exit 1 |

---

## Testing Strategy

### Unit Tests

- `test_loader.py` — verify dequant of each supported quant type against known F32
  values using synthetic tensor fixtures.
- `test_resolver.py` — verify ConversionPlan construction from YAML + tensor list;
  cover all `--uncovered` policies.
- `test_quantiser.py` — round-trip F32 → Q4_K_M → F32, assert SNR above threshold;
  repeat for Q8_0, Q6_K, Q3_K_M.
- `test_warnings.py` — verify each warning tier triggers under the correct
  conditions; verify `--force` suppresses Tier 3.

### Integration Tests

- `test_roundtrip.py` — convert a small synthetic GGUF to Q8_0 (all layers), load
  output with `GGUFReader`, assert all tensor types are Q8_0 and metadata is
  preserved verbatim.
- One downquant integration test that verifies the warning is emitted and the prompt
  blocks unless `--force` is given.

### What Is Not Tested

- Actual perplexity / output quality (out of scope for automated tests).
- Very large models (no 7B+ fixtures in CI; integration tests use synthetic tiny
  models of ~4 layers, hidden size 64).

---

## Future Extensions (out of scope for v0.1)

- `--report` flag: write a JSON summary of all tensor changes for programmatic use.
- `--validate` flag: after writing, re-open the output GGUF and verify every tensor
  type matches the plan.
- GUI / web front-end wrapping both tools.
- Support for GGUF v4 when llama.cpp adopts it.
- Per-expert quantisation for MoE models.
- Automatic base-model fetching (download Q8_0 from HuggingFace if a lossy source
  is detected).
