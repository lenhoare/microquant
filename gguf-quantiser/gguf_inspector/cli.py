"""CLI entry point: gguf-inspect."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from gguf_inspector import __version__
from gguf_inspector.arch import get_arch_mapping
from gguf_inspector.reader import read_gguf
from gguf_inspector.schema import (
    QuantConfig,
    QuantDefaults,
    LayerConfig,
    ModelInfo,
    KVCacheConfig,
    DeviceConfig,
    TurboQuantConfig,
    RoPEConfig,
    TensorOverride,
    QuantType,
)
from gguf_inspector.writer import write_yaml, write_yaml_stdout

app = typer.Typer(add_completion=False, rich_markup_mode="rich")
console = Console(stderr=True)
logger = logging.getLogger(__name__)


def _detect_current_quant(tensors, role: str, layer_idx: int | None = None) -> QuantType | None:
    """Find the current quantization type for a role in the GGUF."""
    for t in tensors:
        if t.role == role and t.layer_index == layer_idx:
            try:
                return QuantType(t.quant_type.name)
            except ValueError:
                return None
    return None


def _build_config(info, arch_name: str, verbose: bool) -> QuantConfig:
    """Construct a fully populated QuantConfig from GGUFInfo."""
    # Model info
    model_info = ModelInfo(
        path=str(info.path),
        arch=arch_name,
        num_layers=info.num_layers,
        context_length=info.metadata.get(f"{info.architecture}.context_length", 0),
        embedding_length=info.metadata.get(f"{info.architecture}.embedding_length", 0),
        head_count=info.metadata.get(f"{info.architecture}.attention.head_count", 0),
        head_count_kv=info.metadata.get(f"{info.architecture}.attention.head_count_kv", 0),
        block_count=info.metadata.get(f"{info.architecture}.block_count", info.num_layers),
    )

    # Defaults — attempt to detect actual quant types from the file
    defaults = QuantDefaults()
    for role in defaults.model_dump().keys():
        if role == "ffn_expert_gate" or role == "ffn_expert_up" or role == "ffn_expert_down":
            continue
        detected = _detect_current_quant(info.tensors, role, layer_idx=None)
        if detected is not None:
            setattr(defaults, role, detected)
        else:
            # Try layer 0 as representative
            detected = _detect_current_quant(info.tensors, role, layer_idx=0)
            if detected is not None:
                setattr(defaults, role, detected)

    # Per-layer configs — only emit overrides that differ from defaults
    layers: list[LayerConfig] = []
    default_values = defaults.model_dump()
    for idx in range(info.num_layers):
        layer = LayerConfig(index=idx)
        for role in default_values.keys():
            if role.startswith("ffn_expert"):
                continue
            detected = _detect_current_quant(info.tensors, role, layer_idx=idx)
            if detected is not None and detected != default_values.get(role):
                setattr(layer, role, detected)
        layers.append(layer)

    # Tensor overrides for unmapped tensors
    tensor_overrides: list[TensorOverride] = []
    for t in info.tensors:
        if t.role is None:
            try:
                qt = QuantType(t.quant_type.name)
            except ValueError:
                qt = None
            tensor_overrides.append(
                TensorOverride(
                    pattern=t.name,
                    quant=qt,
                    comment=f"Unmapped tensor — shape {t.shape}, {t.quant_type.name}",
                )
            )

    # TurboQuant metadata
    tq = TurboQuantConfig()
    imatrix_file = info.metadata.get("quantize.imatrix.file")
    if imatrix_file:
        tq.imatrix_file = str(imatrix_file)
    imatrix_dataset = info.metadata.get("quantize.imatrix.dataset")
    if imatrix_dataset:
        tq.imatrix_dataset = str(imatrix_dataset)

    # KV cache defaults — detect from metadata if possible
    kv = KVCacheConfig()
    # Device defaults
    device = DeviceConfig()
    rope = RoPEConfig()
    # Try to pull rope freq base from metadata
    freq_base = info.metadata.get(f"{info.architecture}.rope.freq_base")
    if freq_base:
        rope.freq_base = float(freq_base)

    return QuantConfig(
        model=model_info,
        defaults=defaults,
        layers=layers,
        tensor_overrides=tensor_overrides,
        kv_cache=kv,
        device=device,
        turboquant=tq,
        rope=rope,
    )


@app.command()
def inspect(
    model_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to the GGUF model file."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output YAML path (default: <model>.quant.yaml)."),
    arch: str | None = typer.Option(None, "--arch", help="Force architecture mapping (default: auto-detect)."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing YAML without prompting."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print YAML to stdout, do not write file."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Print tensor mapping table."),
) -> None:
    """Inspect a GGUF model and generate a fine-grained quantization config YAML."""
    logging.basicConfig(level=logging.DEBUG if verbose else logging.WARNING)

    # ---- Read GGUF --------------------------------------------------------
    arch_name = arch
    if arch_name is None:
        # Quick peek at architecture
        from gguf import GGUFReader
        reader = GGUFReader(str(model_path), mode="r")
        arch_field = reader.fields.get("general.architecture")
        if arch_field is not None:
            try:
                # parts layout for STRING: [len, raw_bytes, type, len2, raw_bytes2]
                # The actual string data is in parts[-1]
                raw = arch_field.parts[-1]
                if isinstance(raw, bytes):
                    arch_name = raw.decode("utf-8", errors="replace")
                elif hasattr(raw, "tobytes"):
                    arch_name = raw.tobytes().decode("utf-8", errors="replace")
                else:
                    arch_name = str(raw)
            except Exception:
                arch_name = "unknown"
        else:
            arch_name = "unknown"

    arch_mapping = get_arch_mapping(arch_name or "llama")
    info = read_gguf(model_path, arch_mapping=arch_mapping)

    if verbose:
        console.print(f"[bold green]Architecture:[/] {info.architecture} (mapped with {arch_mapping.name})")
        console.print(f"[bold green]Layers:[/] {info.num_layers}")
        console.print(f"[bold green]Tensors:[/] {info.num_tensors} (mapped: {info.mapped_count}, unmapped: {len(info.unmapped_names)})")
        if info.unmapped_names:
            table = Table(title="Unmapped Tensors")
            table.add_column("Tensor Name", style="cyan")
            for name in info.unmapped_names[:50]:
                table.add_row(name)
            if len(info.unmapped_names) > 50:
                table.add_row(f"... and {len(info.unmapped_names) - 50} more")
            console.print(table)

    # ---- Build config -----------------------------------------------------
    config = _build_config(info, arch_name or arch_mapping.name, verbose)

    if dry_run:
        console.print(write_yaml_stdout(config))
        raise typer.Exit()

    out_path = output or model_path.with_suffix(model_path.suffix + ".quant.yaml")
    if out_path.exists() and not overwrite:
        confirmed = typer.confirm(f"{out_path} already exists. Overwrite?")
        if not confirmed:
            console.print("Aborted.")
            raise typer.Exit(1)

    write_yaml(config, out_path)
    console.print(f"[bold green]Wrote config:[/] {out_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
