"""Model architecture and quantization presets.

The numbers here are public architecture details (layer counts, attention
heads, etc.) plus typical GGUF bits-per-weight values. They are estimates for
planning, not exact file sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class Quantization:
    name: str
    bpw: float
    quality: str
    description: str


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    params_b: float
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    hidden_size: int
    max_context: int
    active_params_b: Optional[float] = None
    notes: str = ""
    weights_gb_override: Optional[float] = None
    kv_heads_by_layer: Optional[Tuple[int, ...]] = None
    source: str = "preset"

    @property
    def is_moe(self) -> bool:
        return self.active_params_b is not None

    @property
    def weights_are_measured(self) -> bool:
        return self.weights_gb_override is not None


QUANTIZATIONS: Tuple[Quantization, ...] = (
    Quantization(
        name="Q4_K_M",
        bpw=4.85,
        quality="good",
        description="Best size-to-quality balance for most people. The usual first choice.",
    ),
    Quantization(
        name="Q5_K_M",
        bpw=5.67,
        quality="better",
        description="A little sharper than Q4_K_M, at a modest memory cost.",
    ),
    Quantization(
        name="Q6_K",
        bpw=6.56,
        quality="very good",
        description="Close to the original quality, but noticeably larger.",
    ),
    Quantization(
        name="Q8_0",
        bpw=8.50,
        quality="excellent",
        description="Near-lossless. Use it when memory is plentiful.",
    ),
    Quantization(
        name="F16",
        bpw=16.0,
        quality="reference",
        description="Full 16-bit weights. Mostly for comparison and conversion.",
    ),
)

PRIMARY_QUANTS: Tuple[str, ...] = ("Q4_K_M", "Q5_K_M", "Q8_0")

_QUANT_BY_NAME: Dict[str, Quantization] = {q.name.lower(): q for q in QUANTIZATIONS}


def get_quantization(name: str) -> Quantization:
    try:
        return _QUANT_BY_NAME[name.strip().lower()]
    except KeyError:
        options = ", ".join(q.name for q in QUANTIZATIONS)
        raise ValueError(f"Unknown quantization '{name}'. Choose one of: {options}") from None


def primary_quantizations() -> Tuple[Quantization, ...]:
    return tuple(_QUANT_BY_NAME[name.lower()] for name in PRIMARY_QUANTS)


MODELS: Tuple[ModelSpec, ...] = (
    ModelSpec(
        key="llama3.2-1b",
        name="Llama 3.2 1B",
        params_b=1.24,
        layers=16,
        heads=32,
        kv_heads=8,
        head_dim=64,
        hidden_size=2048,
        max_context=131072,
        notes="Tiny and fast. Great for laptops and CPU-only machines.",
    ),
    ModelSpec(
        key="llama3.2-3b",
        name="Llama 3.2 3B",
        params_b=3.21,
        layers=28,
        heads=24,
        kv_heads=8,
        head_dim=128,
        hidden_size=3072,
        max_context=131072,
        notes="Small general-purpose model with long-context support.",
    ),
    ModelSpec(
        key="llama3-8b",
        name="Llama 3 / 3.1 8B",
        params_b=8.03,
        layers=32,
        heads=32,
        kv_heads=8,
        head_dim=128,
        hidden_size=4096,
        max_context=131072,
        notes="A common all-rounder for 8-12 GB GPUs.",
    ),
    ModelSpec(
        key="llama3-70b",
        name="Llama 3 / 3.1 70B",
        params_b=70.55,
        layers=80,
        heads=64,
        kv_heads=8,
        head_dim=128,
        hidden_size=8192,
        max_context=131072,
        notes="Large model. Wants a big GPU or a lot of system RAM.",
    ),
    ModelSpec(
        key="mistral-7b",
        name="Mistral 7B",
        params_b=7.24,
        layers=32,
        heads=32,
        kv_heads=8,
        head_dim=128,
        hidden_size=4096,
        max_context=32768,
        notes="Popular 7B with grouped-query attention.",
    ),
    ModelSpec(
        key="qwen2.5-7b",
        name="Qwen2.5 7B",
        params_b=7.62,
        layers=28,
        heads=28,
        kv_heads=4,
        head_dim=128,
        hidden_size=3584,
        max_context=32768,
        notes="Strong multilingual 7B with a small KV cache.",
    ),
    ModelSpec(
        key="qwen2.5-14b",
        name="Qwen2.5 14B",
        params_b=14.77,
        layers=48,
        heads=40,
        kv_heads=8,
        head_dim=128,
        hidden_size=5120,
        max_context=32768,
        notes="Mid-size model for 12-16 GB GPUs at lower quantizations.",
    ),
    ModelSpec(
        key="qwen2.5-32b",
        name="Qwen2.5 32B",
        params_b=32.76,
        layers=64,
        heads=40,
        kv_heads=8,
        head_dim=128,
        hidden_size=5120,
        max_context=32768,
        notes="Large model for 24 GB GPUs or partial offload.",
    ),
    ModelSpec(
        key="gemma2-9b",
        name="Gemma 2 9B",
        params_b=9.24,
        layers=42,
        heads=16,
        kv_heads=8,
        head_dim=256,
        hidden_size=3584,
        max_context=8192,
        notes="Google model with a larger head dimension.",
    ),
    ModelSpec(
        key="phi3-mini",
        name="Phi-3 Mini",
        params_b=3.82,
        layers=32,
        heads=32,
        kv_heads=32,
        head_dim=96,
        hidden_size=3072,
        max_context=4096,
        notes="Compact model; the standard variant is limited to 4K context.",
    ),
    ModelSpec(
        key="mixtral-8x7b",
        name="Mixtral 8x7B",
        params_b=46.7,
        layers=32,
        heads=32,
        kv_heads=8,
        head_dim=128,
        hidden_size=4096,
        max_context=32768,
        active_params_b=12.9,
        notes="Mixture of experts: fast for its size, but all experts need memory.",
    ),
)

_MODEL_BY_KEY: Dict[str, ModelSpec] = {m.key.lower(): m for m in MODELS}

ALIASES: Dict[str, str] = {
    "llama-3-8b": "llama3-8b",
    "llama3.1-8b": "llama3-8b",
    "llama-3.1-8b": "llama3-8b",
    "llama-3-70b": "llama3-70b",
    "llama3.1-70b": "llama3-70b",
    "llama-3.1-70b": "llama3-70b",
    "llama-3.2-1b": "llama3.2-1b",
    "llama-3.2-3b": "llama3.2-3b",
    "mistral-7b-instruct": "mistral-7b",
    "qwen2.5-7b-instruct": "qwen2.5-7b",
    "qwen2.5-14b-instruct": "qwen2.5-14b",
    "qwen2.5-32b-instruct": "qwen2.5-32b",
    "gemma-2-9b": "gemma2-9b",
    "phi-3-mini": "phi3-mini",
    "mixtral-8x7b-instruct": "mixtral-8x7b",
}


def get_model(key: str) -> ModelSpec:
    normalized = key.strip().lower()
    normalized = ALIASES.get(normalized, normalized)
    try:
        return _MODEL_BY_KEY[normalized]
    except KeyError:
        options = ", ".join(m.key for m in MODELS)
        raise ValueError(f"Unknown model preset '{key}'. Available presets: {options}") from None


def custom_model(
    *,
    name: str,
    params_b: float,
    layers: int,
    kv_heads: int,
    head_dim: int,
    heads: Optional[int] = None,
    hidden_size: Optional[int] = None,
    max_context: int = 8192,
) -> ModelSpec:
    if params_b <= 0:
        raise ValueError("--params must be greater than zero")
    if layers <= 0:
        raise ValueError("--layers must be greater than zero")
    if kv_heads <= 0:
        raise ValueError("--kv-heads must be greater than zero")
    if head_dim <= 0:
        raise ValueError("--head-dim must be greater than zero")
    if max_context <= 0:
        raise ValueError("--max-context must be greater than zero")
    resolved_heads = heads if heads and heads > 0 else kv_heads
    resolved_hidden = hidden_size if hidden_size and hidden_size > 0 else resolved_heads * head_dim
    return ModelSpec(
        key="custom",
        name=name,
        params_b=params_b,
        layers=layers,
        heads=resolved_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=resolved_hidden,
        max_context=max_context,
        notes="User-supplied architecture.",
        source="custom",
    )
