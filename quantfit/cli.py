"""Command-line interface for QuantFit."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .calculator import (
    Hardware,
    analyze,
    analyze_all,
    choose_quantization,
    validate_kv_type,
)
from .presets import (
    MODELS,
    QUANTIZATIONS,
    custom_model,
    get_model,
    get_quantization,
    primary_quantizations,
)
from .report import (
    payload_all,
    payload_single,
    render_all,
    render_single,
)

EPILOG = """\
examples:
  quantfit --ram 32 --vram 12
  quantfit --model llama3-70b --quant Q4_K_M --ram 64 --vram 24 --context 8192
  quantfit --model qwen2.5-7b --all-quants --ram 16 --vram 8
  quantfit --params 7 --layers 32 --kv-heads 8 --head-dim 128 --ram 16 --vram 0
  quantfit --list-models
  quantfit --list-quants
  quantfit --ram 32 --vram 12 --json

Memory is reported in decimal GB (1 GB = 1,000,000,000 bytes), the same unit
used on hardware boxes. Estimates are for planning, not benchmarks.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantfit",
        description=(
            "Estimate RAM/VRAM use and context-window headroom for GGUF models "
            "at common quantizations, with plain-English advice."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"quantfit {__version__}")

    model_group = parser.add_argument_group("model")
    model_group.add_argument(
        "--model",
        help="Preset model key (see --list-models). Defaults to llama3-8b.",
    )
    model_group.add_argument(
        "--params", type=float, help="Custom model size in billions of parameters"
    )
    model_group.add_argument("--layers", type=int, help="Custom model layer count")
    model_group.add_argument("--heads", type=int, help="Custom attention head count")
    model_group.add_argument("--kv-heads", type=int, help="Custom key/value head count")
    model_group.add_argument("--head-dim", type=int, help="Custom head dimension")
    model_group.add_argument("--hidden", type=int, help="Custom hidden size")
    model_group.add_argument(
        "--max-context", type=int, help="Custom model maximum context"
    )
    model_group.add_argument(
        "--name", default="Custom model", help="Display name for a custom model"
    )

    quant_group = parser.add_argument_group("quantization and context")
    quant_group.add_argument(
        "--quant",
        default="auto",
        help="Quantization name (Q4_K_M, Q5_K_M, Q8_0, ...) or 'auto' (default).",
    )
    quant_group.add_argument(
        "--all-quants",
        action="store_true",
        help="Compare every built-in quantization instead of choosing one.",
    )
    quant_group.add_argument(
        "--context",
        type=int,
        default=8192,
        help="Requested context window in tokens (default: 8192).",
    )
    quant_group.add_argument(
        "--kv-type",
        default="f16",
        help="KV cache element type: f16, q8_0, or q4_0 (default: f16).",
    )

    hardware_group = parser.add_argument_group("hardware")
    hardware_group.add_argument(
        "--ram", type=float, help="System RAM in GB (required for a report)"
    )
    hardware_group.add_argument(
        "--vram", type=float, default=0.0, help="GPU VRAM in GB (default: 0)"
    )
    hardware_group.add_argument(
        "--unified-memory",
        action="store_true",
        help="Treat RAM and VRAM as one shared pool (Apple Silicon and similar).",
    )
    hardware_group.add_argument(
        "--os-reserve",
        type=float,
        default=2.0,
        help="RAM to leave for the OS and other apps, in GB (default: 2.0).",
    )
    hardware_group.add_argument(
        "--vram-reserve",
        type=float,
        default=0.75,
        help="VRAM to leave for the display and desktop, in GB (default: 0.75).",
    )

    output_group = parser.add_argument_group("output")
    output_group.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    output_group.add_argument(
        "--list-models", action="store_true", help="List model presets and exit."
    )
    output_group.add_argument(
        "--list-quants", action="store_true", help="List quantizations and exit."
    )
    return parser


def _list_models() -> None:
    print("Available model presets:")
    for model in MODELS:
        moe = ""
        if model.is_moe:
            moe = f", MoE active {model.active_params_b:.1f}B"
        print(
            f"  {model.key:<16} {model.name:<22} "
            f"{model.params_b:>5.1f}B params, {model.layers:>2} layers{moe}"
        )


def _list_quants() -> None:
    print("Available quantizations:")
    for quant in QUANTIZATIONS:
        print(
            f"  {quant.name:<8} ~{quant.bpw:>4.2f} bits/weight  "
            f"{quant.quality:<10} {quant.description}"
        )


def _resolve_model(parser: argparse.ArgumentParser, args: argparse.Namespace):
    custom_flags = [args.layers, args.heads, args.kv_heads, args.head_dim, args.hidden]
    if args.params is not None:
        if args.model is not None:
            parser.error("Use either --model or the custom model flags, not both.")
        missing = [
            flag
            for flag, value in (
                ("--layers", args.layers),
                ("--kv-heads", args.kv_heads),
                ("--head-dim", args.head_dim),
            )
            if value is None
        ]
        if missing:
            parser.error(
                "Custom models need " + ", ".join(missing) + " in addition to --params."
            )
        try:
            return custom_model(
                name=args.name,
                params_b=args.params,
                layers=args.layers,
                kv_heads=args.kv_heads,
                head_dim=args.head_dim,
                heads=args.heads,
                hidden_size=args.hidden,
                max_context=args.max_context if args.max_context is not None else 8192,
            )
        except ValueError as exc:
            parser.error(str(exc))

    if any(value is not None for value in custom_flags) or args.max_context is not None:
        parser.error("Custom model flags require --params as well.")

    try:
        return get_model(args.model if args.model else "llama3-8b")
    except ValueError as exc:
        parser.error(str(exc))


def _validate_hardware(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Hardware:
    if args.ram is None:
        parser.error("--ram is required. Example: quantfit --ram 32 --vram 12")
    if args.ram <= 0:
        parser.error("--ram must be greater than zero.")
    if args.vram < 0:
        parser.error("--vram cannot be negative.")
    if args.context <= 0:
        parser.error("--context must be greater than zero.")
    if args.os_reserve < 0:
        parser.error("--os-reserve cannot be negative.")
    if args.vram_reserve < 0:
        parser.error("--vram-reserve cannot be negative.")
    if args.ram <= args.os_reserve:
        parser.error("--os-reserve must be smaller than --ram.")
    if not args.unified_memory and args.vram > 0 and args.vram <= args.vram_reserve:
        parser.error("--vram-reserve must be smaller than --vram.")

    try:
        validate_kv_type(args.kv_type)
    except ValueError as exc:
        parser.error(str(exc))

    return Hardware(
        ram_gb=args.ram,
        vram_gb=args.vram,
        unified_memory=args.unified_memory,
        os_reserve_gb=args.os_reserve,
        vram_reserve_gb=args.vram_reserve,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        _list_models()
        return 0
    if args.list_quants:
        _list_quants()
        return 0

    model = _resolve_model(parser, args)
    hardware = _validate_hardware(parser, args)

    if args.all_quants:
        analyses = analyze_all(
            model,
            QUANTIZATIONS,
            hardware,
            args.context,
            args.kv_type,
        )
        best = choose_quantization(analyses)
        if args.json:
            print(json.dumps(payload_all(analyses), indent=2))
        else:
            print(render_all(analyses, best))
        return 0

    if args.quant.strip().lower() == "auto":
        candidates = analyze_all(
            model,
            primary_quantizations(),
            hardware,
            args.context,
            args.kv_type,
        )
        analysis = choose_quantization(candidates)
    else:
        try:
            quant = get_quantization(args.quant)
        except ValueError as exc:
            parser.error(str(exc))
        analysis = analyze(
            model,
            quant,
            hardware,
            args.context,
            args.kv_type,
        )

    if args.json:
        print(json.dumps(payload_single(analysis), indent=2))
    else:
        print(render_single(analysis))
    return 0


if __name__ == "__main__":
    sys.exit(main())
