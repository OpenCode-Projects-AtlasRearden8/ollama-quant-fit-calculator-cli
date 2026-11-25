import pytest

from quantfit.calculator import (
    CPU_RUNTIME_OVERHEAD_GB,
    GPU_RUNTIME_OVERHEAD_GB,
    STATUS_CPU_ONLY,
    STATUS_FULL_GPU,
    STATUS_PARTIAL,
    STATUS_TOO_LARGE,
    Hardware,
    analyze,
    analyze_all,
    choose_quantization,
    estimate_kv_cache_gb,
    estimate_max_context,
    estimate_weights_gb,
    kv_per_token_gb,
    validate_kv_type,
)
from quantfit.presets import (
    custom_model,
    get_model,
    get_quantization,
    primary_quantizations,
)

LLAMA = get_model("llama3-8b")
Q4 = get_quantization("Q4_K_M")
Q8 = get_quantization("Q8_0")


def test_weights_estimate():
    assert estimate_weights_gb(7.0, 4.85) == pytest.approx(4.24375)
    assert estimate_weights_gb(8.03, 4.85) == pytest.approx(4.8681875)


def test_kv_cache_estimate():
    per_token = kv_per_token_gb(LLAMA, 2.0)
    assert per_token == pytest.approx(2 * 32 * 8 * 128 * 2 / 1_000_000_000)
    assert estimate_kv_cache_gb(LLAMA, 8192, 2.0) == pytest.approx(per_token * 8192)


def test_quantized_kv_cache_is_smaller():
    f16 = estimate_kv_cache_gb(LLAMA, 8192, 2.0)
    q8 = estimate_kv_cache_gb(LLAMA, 8192, 1.0625)
    q4 = estimate_kv_cache_gb(LLAMA, 8192, 0.5625)
    assert q8 < f16
    assert q4 < q8


def test_full_gpu_fit():
    hardware = Hardware(ram_gb=32, vram_gb=12)
    analysis = analyze(LLAMA, Q4, hardware, 8192)

    assert analysis.status == STATUS_FULL_GPU
    assert analysis.fits
    assert analysis.context_fits
    assert analysis.gpu_layers == LLAMA.layers
    assert analysis.gpu_fraction == pytest.approx(1.0)
    assert analysis.total_needed_gb == pytest.approx(
        analysis.weights_gb + analysis.kv_cache_gb + GPU_RUNTIME_OVERHEAD_GB
    )
    assert analysis.headroom_gb > 0


def test_partial_offload_fit():
    hardware = Hardware(ram_gb=32, vram_gb=4)
    analysis = analyze(LLAMA, Q4, hardware, 2048)

    assert analysis.status == STATUS_PARTIAL
    assert analysis.fits
    assert 1 <= analysis.gpu_layers < LLAMA.layers
    assert 0 < analysis.gpu_fraction < 1
    assert analysis.vram_needed_gb <= hardware.vram_usable_gb + 1e-9
    assert analysis.ram_needed_gb <= hardware.ram_usable_gb + 1e-9


def test_partial_max_context_reports_split_and_rebalanced_values():
    hardware = Hardware(ram_gb=16, vram_gb=8)
    analysis = analyze(LLAMA, Q8, hardware, 8192)

    assert analysis.status == STATUS_PARTIAL
    assert analysis.max_context_tokens >= 8192
    assert analysis.best_max_context_tokens > analysis.max_context_tokens


def test_full_gpu_rebalanced_context_matches_normal_context():
    hardware = Hardware(ram_gb=32, vram_gb=12)
    analysis = analyze(LLAMA, Q4, hardware, 8192)

    assert analysis.status == STATUS_FULL_GPU
    assert analysis.best_max_context_tokens == analysis.max_context_tokens


def test_cpu_only_fit():
    hardware = Hardware(ram_gb=32, vram_gb=0)
    analysis = analyze(LLAMA, Q4, hardware, 4096)

    assert analysis.status == STATUS_CPU_ONLY
    assert analysis.fits
    assert analysis.gpu_layers == 0
    assert analysis.gpu_fraction == 0
    assert analysis.vram_needed_gb == 0
    assert analysis.ram_needed_gb == pytest.approx(analysis.total_needed_gb)
    assert analysis.total_needed_gb == pytest.approx(
        analysis.weights_gb + analysis.kv_cache_gb + CPU_RUNTIME_OVERHEAD_GB
    )


def test_too_large():
    hardware = Hardware(ram_gb=4, vram_gb=0)
    analysis = analyze(LLAMA, Q4, hardware, 8192)

    assert analysis.status == STATUS_TOO_LARGE
    assert not analysis.fits
    assert not analysis.context_fits
    assert analysis.headroom_gb < 0


def test_unified_memory_uses_ram_as_gpu_pool():
    hardware = Hardware(ram_gb=16, vram_gb=0, unified_memory=True)
    analysis = analyze(LLAMA, Q4, hardware, 8192)

    assert hardware.vram_usable_gb == pytest.approx(14.0)
    assert hardware.combined_usable_gb == pytest.approx(14.0)
    assert analysis.status == STATUS_FULL_GPU
    assert analysis.fits


def test_unified_memory_too_large_has_no_gpu_layers():
    hardware = Hardware(ram_gb=8, vram_gb=0, unified_memory=True)
    analysis = analyze(LLAMA, Q8, hardware, 8192)

    assert analysis.status == STATUS_TOO_LARGE
    assert analysis.gpu_layers == 0
    assert analysis.gpu_fraction == 0.0


def test_max_context_is_capped_at_model_maximum():
    hardware = Hardware(ram_gb=128, vram_gb=48)
    analysis = analyze(LLAMA, Q4, hardware, 8192)

    assert analysis.max_context_tokens == LLAMA.max_context
    assert analysis.context_fits


def test_max_context_shrinks_with_small_memory():
    hardware = Hardware(ram_gb=8, vram_gb=0)
    analysis = analyze(LLAMA, Q4, hardware, 8192)

    assert not analysis.fits
    assert 0 < analysis.max_context_tokens < 8192
    assert not analysis.context_fits


def test_requested_context_beyond_trained_maximum_does_not_fit():
    hardware = Hardware(ram_gb=128, vram_gb=48)
    analysis = analyze(LLAMA, Q4, hardware, LLAMA.max_context * 2)

    assert analysis.fits
    assert analysis.max_context_tokens == LLAMA.max_context
    assert not analysis.context_fits


def test_estimate_max_context_matches_manual_full_gpu_math():
    hardware = Hardware(ram_gb=64, vram_gb=12)
    weights = estimate_weights_gb(LLAMA.params_b, Q4.bpw)
    expected_capacity = hardware.vram_usable_gb - weights - GPU_RUNTIME_OVERHEAD_GB
    expected = int(expected_capacity / kv_per_token_gb(LLAMA, 2.0))
    expected = min(expected, LLAMA.max_context)

    assert (
        estimate_max_context(
            LLAMA, hardware, weights, 2.0, status=STATUS_FULL_GPU
        )
        == expected
    )


def test_full_gpu_max_context_uses_vram_not_combined_ram():
    hardware = Hardware(ram_gb=128, vram_gb=12)
    analysis = analyze(LLAMA, Q8, hardware, 8192)

    assert analysis.status == STATUS_FULL_GPU
    assert analysis.max_context_tokens < 20000


def test_choose_prefers_full_gpu_over_higher_quality_partial():
    hardware = Hardware(ram_gb=16, vram_gb=8)
    analyses = analyze_all(LLAMA, primary_quantizations(), hardware, 8192)
    best = choose_quantization(analyses)

    assert best.quantization.name == "Q4_K_M"
    assert best.status == STATUS_FULL_GPU


def test_choose_high_quality_when_memory_is_plentiful():
    hardware = Hardware(ram_gb=64, vram_gb=24)
    analyses = analyze_all(LLAMA, primary_quantizations(), hardware, 8192)
    best = choose_quantization(analyses)

    assert best.quantization.name == "Q8_0"
    assert best.status == STATUS_FULL_GPU


def test_choose_falls_back_when_nothing_fits():
    hardware = Hardware(ram_gb=2, vram_gb=0)
    analyses = analyze_all(LLAMA, primary_quantizations(), hardware, 8192)
    best = choose_quantization(analyses)

    assert best.quantization.name == "Q4_K_M"
    assert best.status == STATUS_TOO_LARGE


def test_moe_uses_total_parameters():
    mixtral = get_model("mixtral-8x7b")
    assert mixtral.is_moe
    hardware = Hardware(ram_gb=64, vram_gb=24)
    analysis = analyze(mixtral, Q4, hardware, 4096)

    assert analysis.weights_gb == pytest.approx(mixtral.params_b * Q4.bpw / 8)
    assert analysis.weights_gb > 20


def test_custom_model():
    model = custom_model(
        name="Test 7B",
        params_b=7,
        layers=32,
        kv_heads=8,
        head_dim=128,
        heads=32,
        max_context=16384,
    )
    assert model.key == "custom"
    assert model.hidden_size == 4096
    assert model.max_context == 16384


def test_custom_model_rejects_bad_values():
    with pytest.raises(ValueError):
        custom_model(name="Bad", params_b=0, layers=32, kv_heads=8, head_dim=128)
    with pytest.raises(ValueError):
        custom_model(name="Bad", params_b=7, layers=0, kv_heads=8, head_dim=128)


def test_validate_kv_type():
    assert validate_kv_type("F16") == "f16"
    assert validate_kv_type("q8_0") == "q8_0"
    with pytest.raises(ValueError):
        validate_kv_type("nope")
