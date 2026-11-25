import json

import pytest

from quantfit import __version__
from quantfit.cli import main


def run_json(capsys, *args):
    code = main(list(args) + ["--json"])
    captured = capsys.readouterr()
    assert code == 0
    return json.loads(captured.out)


def test_single_json_output(capsys):
    payload = run_json(capsys, "--ram", "32", "--vram", "12", "--quant", "Q4_K_M")

    assert payload["tool"] == "quantfit"
    assert payload["version"] == __version__
    assert payload["model"]["key"] == "llama3-8b"
    assert payload["hardware"]["ram_gb"] == 32.0
    assert payload["requested_context_tokens"] == 8192
    assert payload["kv_cache_type"] == "f16"

    result = payload["result"]
    assert result["quantization"]["name"] == "Q4_K_M"
    assert result["fit"]["status"] == "full_gpu"
    assert result["fit"]["fits"] is True
    assert result["memory"]["total_needed_gb"] > 0
    assert isinstance(result["recommendation"], str)
    assert result["recommendation"]
    assert isinstance(result["warnings"], list)


def test_auto_quantization_json(capsys):
    payload = run_json(capsys, "--ram", "16", "--vram", "8")

    assert payload["result"]["quantization"]["name"] == "Q4_K_M"
    assert payload["result"]["fit"]["status"] == "full_gpu"


def test_all_quants_json(capsys):
    payload = run_json(capsys, "--ram", "32", "--vram", "12", "--all-quants")

    assert "results" in payload
    assert "result" not in payload
    names = [item["quantization"]["name"] for item in payload["results"]]
    assert names == ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"]


def test_text_output(capsys):
    code = main(["--ram", "32", "--vram", "12", "--quant", "Q4_K_M"])
    captured = capsys.readouterr()

    assert code == 0
    assert "Verdict: Full GPU offload" in captured.out
    assert "Memory estimate" in captured.out
    assert "Estimated max context" in captured.out


def test_all_quants_text_output(capsys):
    code = main(["--ram", "32", "--vram", "12", "--all-quants"])
    captured = capsys.readouterr()

    assert code == 0
    assert "quantization comparison" in captured.out
    assert "Best pick:" in captured.out
    for name in ("Q4_K_M", "Q5_K_M", "Q8_0"):
        assert name in captured.out


def test_custom_model_json(capsys):
    payload = run_json(
        capsys,
        "--params",
        "7",
        "--layers",
        "32",
        "--kv-heads",
        "8",
        "--head-dim",
        "128",
        "--ram",
        "16",
        "--vram",
        "8",
    )

    assert payload["model"]["key"] == "custom"
    assert payload["model"]["parameters_b"] == 7.0
    assert payload["model"]["layers"] == 32


def test_unified_memory_flag(capsys):
    payload = run_json(capsys, "--ram", "16", "--unified-memory")

    assert payload["hardware"]["unified_memory"] is True
    assert payload["hardware"]["usable_vram_gb"] == 14.0
    assert payload["result"]["fit"]["status"] == "full_gpu"


def test_quantized_kv_cache_flag(capsys):
    payload = run_json(
        capsys, "--ram", "32", "--vram", "12", "--quant", "Q4_K_M", "--kv-type", "q8_0"
    )

    assert payload["kv_cache_type"] == "q8_0"
    f16 = run_json(capsys, "--ram", "32", "--vram", "12", "--quant", "Q4_K_M")
    assert (
        payload["result"]["memory"]["kv_cache_gb"]
        < f16["result"]["memory"]["kv_cache_gb"]
    )


def test_cpu_only_text(capsys):
    code = main(["--ram", "32", "--vram", "0", "--quant", "Q4_K_M"])
    captured = capsys.readouterr()

    assert code == 0
    assert "CPU only" in captured.out


def test_list_models(capsys):
    code = main(["--list-models"])
    captured = capsys.readouterr()

    assert code == 0
    assert "llama3-8b" in captured.out
    assert "mixtral-8x7b" in captured.out


def test_list_quants(capsys):
    code = main(["--list-quants"])
    captured = capsys.readouterr()

    assert code == 0
    assert "Q4_K_M" in captured.out
    assert "Q5_K_M" in captured.out
    assert "Q8_0" in captured.out


def test_unknown_model_exits_with_error(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--model", "not-a-model", "--ram", "16"])
    assert exc.value.code == 2
    assert "Unknown model preset" in capsys.readouterr().err


def test_unknown_quant_exits_with_error(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--ram", "16", "--quant", "Q9_ZZ"])
    assert exc.value.code == 2
    assert "Unknown quantization" in capsys.readouterr().err


def test_missing_ram_exits_with_error(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--vram", "8"])
    assert exc.value.code == 2
    assert "--ram is required" in capsys.readouterr().err


def test_invalid_kv_type_exits_with_error(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--ram", "16", "--kv-type", "f32"])
    assert exc.value.code == 2
    assert "Unknown KV cache type" in capsys.readouterr().err


def test_custom_model_requires_architecture_flags(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--params", "7", "--ram", "16"])
    assert exc.value.code == 2
    assert "--layers" in capsys.readouterr().err


def test_model_and_custom_flags_conflict(capsys):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--model",
                "llama3-8b",
                "--params",
                "7",
                "--layers",
                "32",
                "--kv-heads",
                "8",
                "--head-dim",
                "128",
                "--ram",
                "16",
            ]
        )
    assert exc.value.code == 2
    assert "not both" in capsys.readouterr().err


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
