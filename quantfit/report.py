"""Plain-English reports and JSON serialization."""

from __future__ import annotations

from typing import Dict, List, Optional

from . import __version__
from .calculator import (
    STATUS_CPU_ONLY,
    STATUS_FULL_GPU,
    STATUS_PARTIAL,
    STATUS_TOO_LARGE,
    Hardware,
    QuantAnalysis,
)
from .presets import ModelSpec

STATUS_LABELS = {
    STATUS_FULL_GPU: "Full GPU offload",
    STATUS_PARTIAL: "Partial GPU offload",
    STATUS_CPU_ONLY: "CPU only",
    STATUS_TOO_LARGE: "Does not fit",
}


def _gb(value: float) -> str:
    return f"{value:,.2f} GB"


def _tokens(value: int) -> str:
    return f"{value:,}"


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def recommendation(analysis: QuantAnalysis) -> str:
    model = analysis.model
    quant = analysis.quantization
    hardware = analysis.hardware

    if analysis.status == STATUS_FULL_GPU:
        if hardware.unified_memory:
            text = (
                f"Comfortable fit. {model.name} at {quant.name} needs about "
                f"{_gb(analysis.total_needed_gb)} of shared memory, and your "
                f"{_gb(hardware.ram_usable_gb)} usable memory can hold it. "
                "Everything can stay on the GPU."
            )
        else:
            text = (
                f"Full GPU offload. {model.name} at {quant.name} needs about "
                f"{_gb(analysis.total_needed_gb)}, and your "
                f"{_gb(hardware.vram_usable_gb)} usable VRAM can hold it. "
                "This is the fast, simple setup."
            )
        if analysis.headroom_gb >= 2.0:
            text += (
                f" You have roughly {_gb(analysis.headroom_gb)} to spare, so there "
                "is room for a longer context or a higher-quality quant."
            )
        elif analysis.headroom_gb >= 0.5:
            text += (
                f" About {_gb(analysis.headroom_gb)} is left over, which is a healthy "
                "margin."
            )
        else:
            text += (
                " It fits, but only just. Close other GPU-heavy apps before you run it."
            )
    elif analysis.status == STATUS_PARTIAL:
        text = (
            f"Partial GPU offload. About {analysis.gpu_layers} of {model.layers} "
            f"layers fit on the GPU, so the rest run on the CPU. {model.name} at "
            f"{quant.name} needs roughly {_gb(analysis.total_needed_gb)} across "
            "VRAM and RAM. It will work, but expect slower output than a full-GPU "
            "setup. Choosing a smaller quant or a shorter context can free memory "
            "for more GPU layers."
        )
        if analysis.best_max_context_tokens > analysis.max_context_tokens:
            text += (
                f" If you move more layers to the CPU, the estimated maximum "
                f"context rises to about "
                f"{_tokens(analysis.best_max_context_tokens)} tokens, at the cost "
                "of speed."
            )
    elif analysis.status == STATUS_CPU_ONLY:
        text = (
            f"CPU only. {model.name} at {quant.name} fits in system RAM "
            f"({_gb(analysis.total_needed_gb)} needed) but not in VRAM. It will "
            "run, though expect slow output, often a few tokens per second. "
            "Keep the laptop plugged in and close memory-hungry apps."
        )
    else:
        shortfall = abs(analysis.headroom_gb)
        text = (
            f"Does not fit. {model.name} at {quant.name} with a "
            f"{_tokens(analysis.context_tokens)}-token context needs about "
            f"{_gb(analysis.total_needed_gb)}, which is roughly {_gb(shortfall)} "
            "more than this setup can spare. Try a smaller model, a lower-bit "
            "quantization, a shorter context, or more RAM/VRAM."
        )
        if analysis.max_context_tokens > 0:
            text += (
                f" At {quant.name}, about {_tokens(analysis.max_context_tokens)} "
                "tokens is the estimated maximum context that fits."
            )

    if analysis.fits and not analysis.context_fits:
        text += (
            f" The requested {_tokens(analysis.context_tokens)}-token context is "
            f"too long for the available memory; about "
            f"{_tokens(analysis.max_context_tokens)} tokens is the estimated "
            "maximum. Reduce --context to that value or lower."
        )
    return text


def warnings(analysis: QuantAnalysis) -> List[str]:
    result: List[str] = []
    model = analysis.model
    hardware = analysis.hardware

    if analysis.context_tokens > model.max_context:
        result.append(
            f"Requested context ({_tokens(analysis.context_tokens)} tokens) is above "
            f"{model.name}'s published maximum of {_tokens(model.max_context)} tokens."
        )

    if analysis.fits and not analysis.context_fits:
        result.append(
            f"KV cache for {_tokens(analysis.context_tokens)} tokens is too large; "
            f"the estimated maximum is {_tokens(analysis.max_context_tokens)} tokens."
        )

    if analysis.status == STATUS_FULL_GPU and analysis.headroom_gb < 0.5:
        result.append(
            "VRAM is very tight. Close browsers, games, and other GPU apps before loading."
        )

    if analysis.status == STATUS_PARTIAL:
        result.append(
            f"Only about {analysis.gpu_layers} of {model.layers} layers fit on the GPU. "
            "Partial offload trades speed for the ability to run larger models."
        )
        if analysis.gpu_layers < model.layers / 2:
            result.append(
                "Less than half the layers are on the GPU, so speed may be close to CPU-only."
            )

    if analysis.status == STATUS_CPU_ONLY:
        result.append(
            "CPU inference is much slower than GPU inference. Expect a few tokens per second "
            "on typical laptops."
        )

    if analysis.status == STATUS_TOO_LARGE:
        result.append(
            "Reduce the model size, quantization level, or context length, or add more memory."
        )
        if analysis.max_context_tokens > 0:
            result.append(
                f"At this quantization, the estimated maximum context is "
                f"{_tokens(analysis.max_context_tokens)} tokens."
            )

    if model.is_moe:
        result.append(
            f"Mixture-of-experts model: all experts must be loaded, so plan memory around "
            f"the full {model.params_b:.1f}B parameters, not the "
            f"{model.active_params_b:.1f}B active parameters."
        )

    if analysis.kv_type == "f16" and analysis.context_tokens >= 32768:
        result.append(
            "Tip: a quantized KV cache (--kv-type q8_0) can free memory at long contexts."
        )

    if hardware.unified_memory:
        result.append(
            "Unified memory: the GPU and CPU share the same RAM, so other apps compete "
            "for the same pool."
        )

    return result


def model_dict(model: ModelSpec) -> Dict[str, object]:
    return {
        "key": model.key,
        "name": model.name,
        "parameters_b": model.params_b,
        "active_parameters_b": model.active_params_b,
        "layers": model.layers,
        "attention_heads": model.heads,
        "kv_heads": model.kv_heads,
        "head_dim": model.head_dim,
        "hidden_size": model.hidden_size,
        "max_context_tokens": model.max_context,
        "is_moe": model.is_moe,
        "notes": model.notes,
        "source": model.source,
        "weights_are_measured": model.weights_are_measured,
        "kv_heads_by_layer": (
            list(model.kv_heads_by_layer) if model.kv_heads_by_layer else None
        ),
    }


def hardware_dict(hardware: Hardware) -> Dict[str, object]:
    return {
        "ram_gb": hardware.ram_gb,
        "vram_gb": hardware.vram_gb,
        "unified_memory": hardware.unified_memory,
        "os_reserve_gb": hardware.os_reserve_gb,
        "vram_reserve_gb": hardware.vram_reserve_gb,
        "usable_ram_gb": _round(hardware.ram_usable_gb),
        "usable_vram_gb": _round(hardware.vram_usable_gb),
        "combined_usable_gb": _round(hardware.combined_usable_gb),
    }


def result_dict(analysis: QuantAnalysis) -> Dict[str, object]:
    quant = analysis.quantization
    return {
        "quantization": {
            "name": quant.name,
            "bits_per_weight": quant.bpw,
            "quality": quant.quality,
            "description": quant.description,
        },
        "memory": {
            "weights_gb": _round(analysis.weights_gb),
            "kv_cache_gb": _round(analysis.kv_cache_gb),
            "kv_cache_gb_per_1k_tokens": _round(analysis.kv_per_token_gb * 1000),
            "overhead_gb": _round(analysis.overhead_gb),
            "total_needed_gb": _round(analysis.total_needed_gb),
            "vram_needed_gb": _round(analysis.vram_needed_gb),
            "ram_needed_gb": _round(analysis.ram_needed_gb),
        },
        "fit": {
            "status": analysis.status,
            "label": STATUS_LABELS[analysis.status],
            "fits": analysis.fits,
            "gpu_layers": analysis.gpu_layers,
            "total_layers": analysis.model.layers,
            "gpu_fraction": _round(analysis.gpu_fraction),
            "requested_context_tokens": analysis.context_tokens,
            "max_context_tokens": analysis.max_context_tokens,
            "max_context_with_rebalancing_tokens": analysis.best_max_context_tokens,
            "context_fits": analysis.context_fits,
            "headroom_gb": _round(analysis.headroom_gb),
            "vram_headroom_gb": _round(analysis.vram_headroom_gb),
            "ram_headroom_gb": _round(analysis.ram_headroom_gb),
        },
        "recommendation": recommendation(analysis),
        "warnings": warnings(analysis),
    }


def payload_single(
    analysis: QuantAnalysis, source: Optional[Dict[str, object]] = None
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "tool": "quantfit",
        "version": __version__,
        "model": model_dict(analysis.model),
        "hardware": hardware_dict(analysis.hardware),
        "requested_context_tokens": analysis.context_tokens,
        "kv_cache_type": analysis.kv_type,
        "result": result_dict(analysis),
    }
    if source is not None:
        payload["source"] = source
    return payload


def payload_all(
    analyses: List[QuantAnalysis], source: Optional[Dict[str, object]] = None
) -> Dict[str, object]:
    if not analyses:
        raise ValueError("At least one analysis is required")
    first = analyses[0]
    payload: Dict[str, object] = {
        "tool": "quantfit",
        "version": __version__,
        "model": model_dict(first.model),
        "hardware": hardware_dict(first.hardware),
        "requested_context_tokens": first.context_tokens,
        "kv_cache_type": first.kv_type,
        "results": [result_dict(a) for a in analyses],
    }
    if source is not None:
        payload["source"] = source
    return payload


def _render_memory(analysis: QuantAnalysis) -> List[str]:
    return [
        "Memory estimate",
        "---------------",
        f"  Weights ............  {_gb(analysis.weights_gb)}",
        f"  KV cache ...........  {_gb(analysis.kv_cache_gb)}",
        f"  Runtime overhead ...  {_gb(analysis.overhead_gb)}",
        f"  Total needed .......  {_gb(analysis.total_needed_gb)}",
    ]


def _source_line(source: Optional[Dict[str, object]]) -> Optional[str]:
    if not source or source.get("type") != "gguf":
        return None
    file_name = source.get("file_name", "model.gguf")
    file_size = source.get("file_size_gb")
    if isinstance(file_size, (int, float)):
        return f"Source:       GGUF file {file_name} ({file_size:,.2f} GB on disk)"
    return f"Source:       GGUF file {file_name}"


def render_single(
    analysis: QuantAnalysis, source: Optional[Dict[str, object]] = None
) -> str:
    model = analysis.model
    quant = analysis.quantization
    hardware = analysis.hardware

    lines = [
        "QuantFit - GGUF memory & context estimator",
        "==========================================",
        f"Model:        {model.name} ({model.params_b:.1f}B parameters, "
        f"{model.layers} layers)",
    ]
    source_line = _source_line(source)
    if source_line:
        lines.append(source_line)
    lines.extend(
        [
            f"Quantization: {quant.name} (~{quant.bpw:.2f} bits/weight, {quant.quality})",
            f"Hardware:     {hardware.ram_gb:,.1f} GB RAM, {hardware.vram_gb:,.1f} GB VRAM"
            + (" (unified)" if hardware.unified_memory else ""),
            f"Usable:       {_gb(hardware.ram_usable_gb)} RAM, "
            f"{_gb(hardware.vram_usable_gb)} VRAM",
            f"Context:      {_tokens(analysis.context_tokens)} tokens "
            f"({analysis.kv_type} KV cache)",
            "",
        ]
    )
    lines.extend(_render_memory(analysis))
    lines.extend(
        [
            "",
            f"Verdict: {STATUS_LABELS[analysis.status]}",
            recommendation(analysis),
            "",
        ]
    )
    if analysis.max_context_tokens > 0:
        lines.append(
            f"Estimated max context: {_tokens(analysis.max_context_tokens)} tokens "
            f"at this layer split (model maximum: {_tokens(model.max_context)})"
        )
    else:
        lines.append(
            "Estimated max context: none - the model weights alone do not fit "
            f"(model maximum: {_tokens(model.max_context)})"
        )
    if (
        analysis.status == STATUS_PARTIAL
        and analysis.best_max_context_tokens > analysis.max_context_tokens
    ):
        lines.append(
            f"With more layers on the CPU: up to "
            f"{_tokens(analysis.best_max_context_tokens)} tokens (slower)."
        )

    if analysis.fits and analysis.context_fits:
        spare = max(0, analysis.max_context_tokens - analysis.context_tokens)
        lines.append(
            f"Context headroom: about {_tokens(spare)} tokens to spare at the "
            "requested context."
        )

    warning_list = warnings(analysis)
    if source and isinstance(source.get("warnings"), list):
        warning_list.extend(f"GGUF: {item}" for item in source["warnings"])
    if warning_list:
        lines.extend(["", "Notes"])
        lines.extend(f"  - {item}" for item in warning_list)

    return "\n".join(lines)


def render_all(
    analyses: List[QuantAnalysis],
    best: QuantAnalysis,
    source: Optional[Dict[str, object]] = None,
) -> str:
    first = analyses[0]
    model = first.model
    hardware = first.hardware

    header = (
        f"{'Quant':<8} {'Weights':>10} {'KV cache':>10} {'Total':>10} "
        f"{'Verdict':<22} {'Max context':>12}"
    )
    lines = [
        "QuantFit - quantization comparison",
        "==================================",
        f"Model:    {model.name} ({model.params_b:.1f}B parameters, {model.layers} layers)",
    ]
    source_line = _source_line(source)
    if source_line:
        lines.append(source_line)
    lines.extend(
        [
            f"Hardware: {hardware.ram_gb:,.1f} GB RAM, {hardware.vram_gb:,.1f} GB VRAM"
            + (" (unified)" if hardware.unified_memory else ""),
            f"Context:  {_tokens(first.context_tokens)} tokens "
            f"({first.kv_type} KV cache)",
            "",
            header,
            "-" * len(header),
        ]
    )
    for analysis in analyses:
        lines.append(
            f"{analysis.quantization.name:<8} "
            f"{analysis.weights_gb:>8.2f} GB "
            f"{analysis.kv_cache_gb:>8.2f} GB "
            f"{analysis.total_needed_gb:>8.2f} GB "
            f"{STATUS_LABELS[analysis.status]:<22} "
            f"{_tokens(analysis.max_context_tokens):>12}"
        )
    lines.extend(
        [
            "",
            f"Best pick: {best.quantization.name}",
            recommendation(best),
        ]
    )
    warning_list = warnings(best)
    if warning_list:
        lines.extend(["", "Notes for the best pick"])
        lines.extend(f"  - {item}" for item in warning_list)
    lines.append("")
    lines.append("Tip: run again without --all-quants for a detailed single-quant report.")
    return "\n".join(lines)
