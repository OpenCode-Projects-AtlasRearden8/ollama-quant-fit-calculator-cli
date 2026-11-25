import json
import struct

import pytest

from quantfit.calculator import kv_per_token_gb
from quantfit.cli import main
from quantfit.gguf import (
    GGUFError,
    model_spec_from_gguf,
    quantization_for_gguf,
    read_gguf,
)

TYPE_UINT32 = 4
TYPE_STRING = 8
TYPE_ARRAY = 9


def _string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _kv(key: str, value_type: int, payload: bytes) -> bytes:
    return _string(key) + struct.pack("<I", value_type) + payload


def _kv_string(key: str, value: str) -> bytes:
    return _kv(key, TYPE_STRING, _string(value))


def _kv_u32(key: str, value: int) -> bytes:
    return _kv(key, TYPE_UINT32, struct.pack("<I", value))


def _kv_array_u32(key: str, values) -> bytes:
    payload = (
        struct.pack("<I", TYPE_UINT32)
        + struct.pack("<Q", len(values))
        + b"".join(struct.pack("<I", value) for value in values)
    )
    return _kv(key, TYPE_ARRAY, payload)


def _tensor(name: str, dims, tensor_type: int = 0) -> bytes:
    return (
        _string(name)
        + struct.pack("<I", len(dims))
        + b"".join(struct.pack("<Q", dim) for dim in dims)
        + struct.pack("<I", tensor_type)
        + struct.pack("<Q", 0)
    )


def build_gguf(
    metadata,
    tensors,
    version: int = 3,
    pad_to: int = 0,
) -> bytes:
    data = (
        b"GGUF"
        + struct.pack("<I", version)
        + struct.pack("<Q", len(tensors))
        + struct.pack("<Q", len(metadata))
        + b"".join(metadata)
        + b"".join(tensors)
    )
    if pad_to > len(data):
        data += b"\0" * (pad_to - len(data))
    return data


def base_metadata(kv_heads=8):
    return [
        _kv_string("general.architecture", "llama"),
        _kv_string("general.name", "Synthetic Tiny"),
        _kv_u32("llama.block_count", 32),
        _kv_u32("llama.attention.head_count", 32),
        _kv_u32("llama.attention.head_count_kv", kv_heads),
        _kv_u32("llama.attention.key_length", 128),
        _kv_u32("llama.embedding_length", 4096),
        _kv_u32("llama.context_length", 131072),
    ]


def base_tensors():
    return [_tensor("token_embd.weight", (1000, 1000))]


def test_read_gguf_architecture_and_size(tmp_path):
    data = build_gguf(base_metadata(), base_tensors(), pad_to=606_250)
    path = tmp_path / "synthetic-Q4_K_M.gguf"
    path.write_bytes(data)

    info = read_gguf(str(path))

    assert info.version == 3
    assert info.architecture == "llama"
    assert info.name == "Synthetic Tiny"
    assert info.layers == 32
    assert info.heads == 32
    assert info.kv_heads == 8
    assert info.head_dim == 128
    assert info.hidden_size == 4096
    assert info.max_context == 131072
    assert info.tensor_count == 1
    assert info.params_b == pytest.approx(1_000_000 / 1_000_000_000)
    assert info.file_size_bytes == len(data)
    assert info.derived_bpw == pytest.approx(4.85)


def test_model_spec_uses_measured_weight_size(tmp_path):
    data = build_gguf(base_metadata(), base_tensors(), pad_to=606_250)
    path = tmp_path / "synthetic-Q4_K_M.gguf"
    path.write_bytes(data)

    model = model_spec_from_gguf(read_gguf(str(path)))

    assert model.source == "gguf"
    assert model.weights_are_measured
    assert model.weights_gb_override == pytest.approx(len(data) / 1_000_000_000)


def test_per_layer_kv_heads_are_summed(tmp_path):
    metadata = base_metadata()
    metadata = [
        item
        for item in metadata
        if b"head_count_kv" not in item
    ]
    metadata.append(_kv_array_u32("llama.attention.head_count_kv", [8, 8, 4, 4]))
    metadata = [
        _kv_u32("llama.block_count", 4) if b"block_count" in item else item
        for item in metadata
    ]
    data = build_gguf(metadata, base_tensors())
    path = tmp_path / "synthetic-kv-array.gguf"
    path.write_bytes(data)

    info = read_gguf(str(path))
    model = model_spec_from_gguf(info)

    assert info.kv_heads_by_layer == (8, 8, 4, 4)
    assert info.kv_heads == 8
    expected = 2.0 * (8 + 8 + 4 + 4) * info.head_dim * 2.0 / 1_000_000_000
    assert kv_per_token_gb(model, 2.0) == pytest.approx(expected)


def test_split_gguf_warns_about_partial_size(tmp_path):
    metadata = base_metadata() + [
        _kv_u32("split.count", 2),
        _kv_u32("split.no", 0),
    ]
    data = build_gguf(metadata, base_tensors())
    path = tmp_path / "synthetic-Q4_K_M-00001-of-00002.gguf"
    path.write_bytes(data)

    info = read_gguf(str(path))

    assert any("split GGUF" in warning for warning in info.warnings)
    assert any("shard 1 of 2" in warning for warning in info.warnings)


def test_quantization_detected_from_filename(tmp_path):
    data = build_gguf(base_metadata(), base_tensors(), pad_to=606_250)
    path = tmp_path / "synthetic-Q5_K_M.gguf"
    path.write_bytes(data)

    info = read_gguf(str(path))
    quant = quantization_for_gguf(info)

    assert quant.name == "Q5_K_M"
    assert quant.bpw == pytest.approx(4.85)


def test_quantization_requested_name_overrides_label(tmp_path):
    data = build_gguf(base_metadata(), base_tensors(), pad_to=606_250)
    path = tmp_path / "synthetic.gguf"
    path.write_bytes(data)

    info = read_gguf(str(path))
    quant = quantization_for_gguf(info, "Q8_0")

    assert quant.name == "Q8_0"
    assert quant.bpw == pytest.approx(4.85)


def test_requested_quant_conflicting_with_filename_raises(tmp_path):
    data = build_gguf(base_metadata(), base_tensors(), pad_to=606_250)
    path = tmp_path / "synthetic-Q8_0.gguf"
    path.write_bytes(data)

    info = read_gguf(str(path))
    with pytest.raises(ValueError) as exc:
        quantization_for_gguf(info, "Q4_K_M")
    assert "filename suggests Q8_0" in str(exc.value)


def test_missing_architecture_values_raise(tmp_path):
    metadata = [
        _kv_string("general.architecture", "llama"),
        _kv_u32("llama.attention.head_count", 32),
    ]
    data = build_gguf(metadata, base_tensors())
    path = tmp_path / "broken.gguf"
    path.write_bytes(data)

    with pytest.raises(GGUFError) as exc:
        read_gguf(str(path))
    assert "block_count" in str(exc.value)


def test_bad_magic_raises(tmp_path):
    path = tmp_path / "not-a-model.gguf"
    path.write_bytes(b"NOPE" + b"\0" * 100)

    with pytest.raises(GGUFError) as exc:
        read_gguf(str(path))
    assert "magic" in str(exc.value)


def test_unsupported_version_raises(tmp_path):
    data = build_gguf(base_metadata(), base_tensors(), version=99)
    path = tmp_path / "future.gguf"
    path.write_bytes(data)

    with pytest.raises(GGUFError) as exc:
        read_gguf(str(path))
    assert "Unsupported GGUF version" in str(exc.value)


def test_truncated_file_raises(tmp_path):
    data = build_gguf(base_metadata(), base_tensors())[:-8]
    path = tmp_path / "short.gguf"
    path.write_bytes(data)

    with pytest.raises(GGUFError) as exc:
        read_gguf(str(path))
    assert "Unexpected end of file" in str(exc.value)


def test_cli_rejects_gguf_with_model(tmp_path, capsys):
    data = build_gguf(base_metadata(), base_tensors())
    path = tmp_path / "synthetic.gguf"
    path.write_bytes(data)

    with pytest.raises(SystemExit) as exc:
        main(["--gguf", str(path), "--model", "llama3-8b", "--ram", "16"])

    assert exc.value.code == 2
    assert "--gguf cannot be combined with --model" in capsys.readouterr().err


def test_cli_rejects_gguf_with_all_quants(tmp_path, capsys):
    data = build_gguf(base_metadata(), base_tensors())
    path = tmp_path / "synthetic.gguf"
    path.write_bytes(data)

    with pytest.raises(SystemExit) as exc:
        main(["--gguf", str(path), "--all-quants", "--ram", "16"])

    assert exc.value.code == 2
    assert "--all-quants cannot be combined with --gguf" in capsys.readouterr().err


def test_cli_reads_gguf_json(tmp_path, capsys):
    data = build_gguf(base_metadata(), base_tensors(), pad_to=606_250)
    path = tmp_path / "synthetic-Q4_K_M.gguf"
    path.write_bytes(data)

    code = main(
        ["--gguf", str(path), "--ram", "32", "--vram", "12", "--json"]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["source"]["type"] == "gguf"
    assert payload["source"]["file_name"] == "synthetic-Q4_K_M.gguf"
    assert payload["source"]["architecture"] == "llama"
    assert payload["source"]["derived_bits_per_weight"] == pytest.approx(4.85)
    assert payload["model"]["source"] == "gguf"
    assert payload["model"]["weights_are_measured"] is True
    assert payload["result"]["quantization"]["name"] == "Q4_K_M"
    assert payload["result"]["memory"]["weights_gb"] == pytest.approx(
        round(len(data) / 1_000_000_000, 3)
    )


def test_cli_reads_gguf_text(tmp_path, capsys):
    data = build_gguf(base_metadata(), base_tensors(), pad_to=606_250)
    path = tmp_path / "synthetic-Q4_K_M.gguf"
    path.write_bytes(data)

    code = main(["--gguf", str(path), "--ram", "32", "--vram", "12"])
    output = capsys.readouterr().out

    assert code == 0
    assert "Source:       GGUF file synthetic-Q4_K_M.gguf" in output
    assert "Verdict:" in output


def test_cli_gguf_rejects_all_quants(tmp_path, capsys):
    data = build_gguf(base_metadata(), base_tensors())
    path = tmp_path / "synthetic-Q4_K_M.gguf"
    path.write_bytes(data)

    with pytest.raises(SystemExit) as exc:
        main(["--gguf", str(path), "--all-quants", "--ram", "32"])
    assert exc.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_cli_gguf_rejects_model_flags(tmp_path, capsys):
    data = build_gguf(base_metadata(), base_tensors())
    path = tmp_path / "synthetic-Q4_K_M.gguf"
    path.write_bytes(data)

    with pytest.raises(SystemExit) as exc:
        main(["--gguf", str(path), "--model", "llama3-8b", "--ram", "32"])
    assert exc.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_cli_gguf_missing_file_exits_with_error(tmp_path, capsys):
    missing = tmp_path / "missing.gguf"

    with pytest.raises(SystemExit) as exc:
        main(["--gguf", str(missing), "--ram", "32"])
    assert exc.value.code == 2
    assert "Could not read GGUF file" in capsys.readouterr().err
