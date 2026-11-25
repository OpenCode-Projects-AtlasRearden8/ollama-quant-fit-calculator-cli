"""Memory math for GGUF weights, KV cache, and hardware fit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from .presets import ModelSpec, Quantization

GB = 1_000_000_000

GPU_RUNTIME_OVERHEAD_GB = 1.0
CPU_RUNTIME_OVERHEAD_GB = 0.6

KV_BYTES_PER_ELEMENT = {
    "f16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}

STATUS_FULL_GPU = "full_gpu"
STATUS_PARTIAL = "partial_offload"
STATUS_CPU_ONLY = "cpu_only"
STATUS_TOO_LARGE = "too_large"

_EPSILON = 1e-9


@dataclass(frozen=True)
class Hardware:
    ram_gb: float
    vram_gb: float = 0.0
    unified_memory: bool = False
    os_reserve_gb: float = 2.0
    vram_reserve_gb: float = 0.75

    @property
    def ram_usable_gb(self) -> float:
        return max(0.0, self.ram_gb - self.os_reserve_gb)

    @property
    def vram_usable_gb(self) -> float:
        if self.unified_memory:
            return self.ram_usable_gb
        return max(0.0, self.vram_gb - self.vram_reserve_gb)

    @property
    def combined_usable_gb(self) -> float:
        if self.unified_memory:
            return self.ram_usable_gb
        return self.ram_usable_gb + self.vram_usable_gb


@dataclass(frozen=True)
class QuantAnalysis:
    model: ModelSpec
    quantization: Quantization
    hardware: Hardware
    context_tokens: int
    kv_type: str
    kv_bytes_per_element: float
    kv_per_token_gb: float
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_needed_gb: float
    vram_needed_gb: float
    ram_needed_gb: float
    status: str
    gpu_layers: int
    gpu_fraction: float
    max_context_tokens: int
    best_max_context_tokens: int
    context_fits: bool
    headroom_gb: float
    vram_headroom_gb: float
    ram_headroom_gb: float

    @property
    def fits(self) -> bool:
        return self.status != STATUS_TOO_LARGE


def validate_kv_type(kv_type: str) -> str:
    normalized = kv_type.strip().lower()
    if normalized not in KV_BYTES_PER_ELEMENT:
        options = ", ".join(KV_BYTES_PER_ELEMENT)
        raise ValueError(f"Unknown KV cache type '{kv_type}'. Choose one of: {options}")
    return normalized


def estimate_weights_gb(params_b: float, bpw: float) -> float:
    """GGUF file size estimate: parameters x bits-per-weight / 8."""
    return params_b * bpw / 8.0


def kv_per_token_gb(model: ModelSpec, kv_bytes_per_element: float) -> float:
    """KV cache growth per token.

    Two tensors (keys and values) for every layer, using the model's number of
    key/value heads and head dimension. Grouped-query attention is handled by
    ``kv_heads`` (which is smaller than the attention head count). When a GGUF
    file supplies per-layer KV head counts, their sum is used instead.
    """
    if model.kv_heads_by_layer:
        kv_head_total = sum(model.kv_heads_by_layer)
    else:
        kv_head_total = model.layers * model.kv_heads
    return 2.0 * kv_head_total * model.head_dim * kv_bytes_per_element / GB


def estimate_kv_cache_gb(
    model: ModelSpec, context_tokens: int, kv_bytes_per_element: float
) -> float:
    return kv_per_token_gb(model, kv_bytes_per_element) * max(0, context_tokens)


def _too_large_headroom(
    hardware: Hardware,
    weights: float,
    kv_cache: float,
) -> Tuple[float, float, float]:
    """Return (headroom, vram_headroom, ram_headroom) when nothing fits."""
    gpu_head = hardware.vram_usable_gb - (
        weights + kv_cache + GPU_RUNTIME_OVERHEAD_GB
    )
    if hardware.unified_memory:
        ram_head = hardware.ram_usable_gb - (
            weights + kv_cache + GPU_RUNTIME_OVERHEAD_GB
        )
        headroom = min(gpu_head, ram_head)
    else:
        ram_head = hardware.ram_usable_gb - (
            weights + kv_cache + CPU_RUNTIME_OVERHEAD_GB
        )
        # On a non-unified machine, RAM is what blocks a CPU/partial fallback.
        headroom = ram_head
    return headroom, gpu_head, ram_head


def _partial_context_capacity(
    hardware: Hardware, weights_gb: float, layers: int
) -> float:
    """Best KV-cache capacity when splitting layers between GPU and CPU.

    The split that maximizes context is not always the split chosen for the
    requested context. This searches whole-layer splits so the reported maximum
    reflects the best achievable partial-offload placement.
    """
    if (
        layers <= 1
        or hardware.vram_usable_gb <= 0
        or hardware.ram_usable_gb <= 0
    ):
        return 0.0

    best = 0.0
    for gpu_layers in range(1, layers):
        fraction = gpu_layers / layers
        gpu_capacity = (
            hardware.vram_usable_gb - GPU_RUNTIME_OVERHEAD_GB
        ) / fraction - weights_gb
        cpu_capacity = (
            hardware.ram_usable_gb - CPU_RUNTIME_OVERHEAD_GB
        ) / (1.0 - fraction) - weights_gb
        capacity = min(gpu_capacity, cpu_capacity)
        if capacity > best:
            best = capacity
    return best


def estimate_max_context(
    model: ModelSpec,
    hardware: Hardware,
    weights_gb: float,
    kv_bytes_per_element: float,
    status: Optional[str] = None,
    gpu_fraction: float = 1.0,
) -> int:
    """Largest context that is estimated to fit.

    When ``status`` is supplied, the result reflects that placement: full GPU
    uses VRAM, CPU-only uses RAM, and partial offload respects both pools at the
    given GPU layer fraction. When ``status`` is omitted, the most generous
    viable placement is used, which is useful for suggesting how much context
    could fit after lowering the request. The result is capped at the model's
    published maximum context.
    """
    per_token = kv_per_token_gb(model, kv_bytes_per_element)
    if per_token <= 0:
        return 0

    if status == STATUS_FULL_GPU:
        pool = (
            hardware.ram_usable_gb if hardware.unified_memory else hardware.vram_usable_gb
        )
        capacity = pool - weights_gb - GPU_RUNTIME_OVERHEAD_GB
    elif status == STATUS_CPU_ONLY:
        capacity = hardware.ram_usable_gb - weights_gb - CPU_RUNTIME_OVERHEAD_GB
    elif status == STATUS_PARTIAL:
        fraction = min(1.0, max(0.0, gpu_fraction))
        limits: List[float] = []
        if fraction > 0:
            limits.append(
                (hardware.vram_usable_gb - GPU_RUNTIME_OVERHEAD_GB) / fraction
                - weights_gb
            )
        if fraction < 1:
            limits.append(
                (hardware.ram_usable_gb - CPU_RUNTIME_OVERHEAD_GB) / (1.0 - fraction)
                - weights_gb
            )
        capacity = min(limits) if limits else 0.0
    else:
        capacity_candidates: List[float] = []
        if hardware.unified_memory:
            capacity_candidates.append(
                hardware.ram_usable_gb - weights_gb - GPU_RUNTIME_OVERHEAD_GB
            )
        else:
            if hardware.vram_usable_gb > 0:
                capacity_candidates.append(
                    hardware.vram_usable_gb - weights_gb - GPU_RUNTIME_OVERHEAD_GB
                )
            capacity_candidates.append(
                hardware.ram_usable_gb - weights_gb - CPU_RUNTIME_OVERHEAD_GB
            )
            if hardware.vram_usable_gb > 0 and hardware.ram_usable_gb > 0:
                capacity_candidates.append(
                    _partial_context_capacity(hardware, weights_gb, model.layers)
                )
        capacity = max([c for c in capacity_candidates if c > 0], default=0.0)

    max_tokens = int(max(0.0, capacity) / per_token)
    return max(0, min(max_tokens, model.max_context))


def analyze(
    model: ModelSpec,
    quantization: Quantization,
    hardware: Hardware,
    context_tokens: int,
    kv_type: str = "f16",
) -> QuantAnalysis:
    kv_type = validate_kv_type(kv_type)
    kv_bytes = KV_BYTES_PER_ELEMENT[kv_type]
    if model.weights_gb_override is not None:
        weights = model.weights_gb_override
    else:
        weights = estimate_weights_gb(model.params_b, quantization.bpw)
    kv_cache = estimate_kv_cache_gb(model, context_tokens, kv_bytes)
    per_token = kv_per_token_gb(model, kv_bytes)

    gpu_overhead = GPU_RUNTIME_OVERHEAD_GB
    cpu_overhead = CPU_RUNTIME_OVERHEAD_GB

    if hardware.unified_memory:
        total = weights + kv_cache + gpu_overhead
        if total <= hardware.ram_usable_gb + _EPSILON:
            status = STATUS_FULL_GPU
            gpu_layers = model.layers
            gpu_fraction = 1.0
        else:
            status = STATUS_TOO_LARGE
            gpu_layers = 0
            gpu_fraction = 0.0
        overhead = gpu_overhead
        vram_needed = total
        ram_needed = 0.0
        vram_headroom = hardware.vram_usable_gb - total
        ram_headroom = hardware.ram_usable_gb
        headroom = min(vram_headroom, ram_headroom)
    else:
        gpu_need = weights + kv_cache + gpu_overhead
        if hardware.vram_usable_gb > 0 and gpu_need <= hardware.vram_usable_gb + _EPSILON:
            status = STATUS_FULL_GPU
            gpu_layers = model.layers
            gpu_fraction = 1.0
            overhead = gpu_overhead
            vram_needed = gpu_need
            ram_needed = 0.0
            vram_headroom = hardware.vram_usable_gb - gpu_need
            ram_headroom = hardware.ram_usable_gb
            headroom = min(vram_headroom, ram_headroom)
        else:
            gpu_layers = 0
            gpu_fraction = 0.0
            if hardware.vram_usable_gb > gpu_overhead and (weights + kv_cache) > 0:
                raw_fraction = (hardware.vram_usable_gb - gpu_overhead) / (
                    weights + kv_cache
                )
                gpu_layers = min(
                    max(0, model.layers - 1), int(raw_fraction * model.layers)
                )
                gpu_fraction = gpu_layers / model.layers if model.layers else 0.0

            if gpu_layers >= 1:
                vram_needed = gpu_fraction * (weights + kv_cache) + gpu_overhead
                ram_needed = (
                    (1.0 - gpu_fraction) * (weights + kv_cache) + cpu_overhead
                )
                overhead = gpu_overhead + cpu_overhead
                vram_headroom = hardware.vram_usable_gb - vram_needed
                ram_headroom = hardware.ram_usable_gb - ram_needed
                headroom = min(vram_headroom, ram_headroom)
                if ram_needed <= hardware.ram_usable_gb + _EPSILON:
                    status = STATUS_PARTIAL
                else:
                    status = STATUS_TOO_LARGE
            else:
                ram_need = weights + kv_cache + cpu_overhead
                vram_needed = 0.0
                ram_needed = ram_need
                overhead = cpu_overhead
                vram_headroom = hardware.vram_usable_gb
                ram_headroom = hardware.ram_usable_gb - ram_need
                headroom = min(vram_headroom, ram_headroom)
                if ram_need <= hardware.ram_usable_gb + _EPSILON:
                    status = STATUS_CPU_ONLY
                else:
                    status = STATUS_TOO_LARGE

    if status == STATUS_TOO_LARGE:
        headroom, vram_headroom, ram_headroom = _too_large_headroom(
            hardware, weights, kv_cache
        )

    max_context = estimate_max_context(
        model,
        hardware,
        weights,
        kv_bytes,
        status=status,
        gpu_fraction=gpu_fraction,
    )
    if status == STATUS_PARTIAL and per_token > 0:
        best_capacity = _partial_context_capacity(hardware, weights, model.layers)
        best_max_context = min(
            int(max(0.0, best_capacity) / per_token), model.max_context
        )
    else:
        best_max_context = max_context
    total_needed = weights + kv_cache + overhead
    fits = status != STATUS_TOO_LARGE
    context_fits = fits and context_tokens <= max_context

    return QuantAnalysis(
        model=model,
        quantization=quantization,
        hardware=hardware,
        context_tokens=context_tokens,
        kv_type=kv_type,
        kv_bytes_per_element=kv_bytes,
        kv_per_token_gb=per_token,
        weights_gb=weights,
        kv_cache_gb=kv_cache,
        overhead_gb=overhead,
        total_needed_gb=total_needed,
        vram_needed_gb=vram_needed,
        ram_needed_gb=ram_needed,
        status=status,
        gpu_layers=gpu_layers,
        gpu_fraction=gpu_fraction,
        max_context_tokens=max_context,
        best_max_context_tokens=best_max_context,
        context_fits=context_fits,
        headroom_gb=headroom,
        vram_headroom_gb=vram_headroom,
        ram_headroom_gb=ram_headroom,
    )


def analyze_all(
    model: ModelSpec,
    quantizations: Iterable[Quantization],
    hardware: Hardware,
    context_tokens: int,
    kv_type: str = "f16",
) -> List[QuantAnalysis]:
    return [
        analyze(model, quantization, hardware, context_tokens, kv_type)
        for quantization in quantizations
    ]


_STATUS_RANK = {
    STATUS_FULL_GPU: 3,
    STATUS_PARTIAL: 2,
    STATUS_CPU_ONLY: 1,
    STATUS_TOO_LARGE: 0,
}


def _best_status_group(analyses: List[QuantAnalysis]) -> List[QuantAnalysis]:
    best_rank = max(_STATUS_RANK[a.status] for a in analyses)
    return [a for a in analyses if _STATUS_RANK[a.status] == best_rank]


def choose_quantization(
    analyses: List[QuantAnalysis],
) -> QuantAnalysis:
    """Pick the best quant that runs.

    Preference order: full GPU, then partial offload, then CPU-only, then the
    least-bad option. Within the best placement, prefer the highest quality
    (largest bits per weight) whose requested context fits. If no context fits,
    prefer the smallest quant for maximum context headroom.
    """
    if not analyses:
        raise ValueError("At least one analysis is required")

    fitting = [a for a in analyses if a.fits and a.context_fits]
    if fitting:
        group = _best_status_group(fitting)
        return max(group, key=lambda a: a.quantization.bpw)

    fitting_memory = [a for a in analyses if a.fits]
    if fitting_memory:
        group = _best_status_group(fitting_memory)
        return min(group, key=lambda a: a.quantization.bpw)

    return min(analyses, key=lambda a: a.total_needed_gb)
