import json

from quantfit.calculator import (
    STATUS_TOO_LARGE,
    Hardware,
    analyze,
)
from quantfit.presets import get_model, get_quantization
from quantfit.report import payload_single, recommendation, result_dict, warnings

LLAMA = get_model("llama3-8b")
MIXTRAL = get_model("mixtral-8x7b")
Q4 = get_quantization("Q4_K_M")


def test_recommendation_for_full_gpu_is_plain_english():
    analysis = analyze(LLAMA, Q4, Hardware(32, 12), 8192)
    text = recommendation(analysis)

    assert "Full GPU offload" in text
    assert "GB" in text


def test_warnings_mention_moe_memory():
    analysis = analyze(MIXTRAL, Q4, Hardware(64, 24), 4096)
    text = " ".join(warnings(analysis))

    assert "Mixture-of-experts" in text
    assert "all experts" in text


def test_warnings_mention_context_above_model_maximum():
    analysis = analyze(LLAMA, Q4, Hardware(128, 48), LLAMA.max_context * 2)
    text = " ".join(warnings(analysis))

    assert "published maximum" in text
    assert "131,072" in text


def test_too_large_recommendation_suggests_shorter_context():
    analysis = analyze(LLAMA, Q4, Hardware(8, 0), 8192)
    text = recommendation(analysis)

    assert analysis.status == STATUS_TOO_LARGE
    assert "estimated maximum context" in text


def test_result_dict_is_json_safe():
    analysis = analyze(LLAMA, Q4, Hardware(32, 12), 8192)
    data = result_dict(analysis)
    encoded = json.dumps(data)

    assert '"status": "full_gpu"' in encoded
    assert "Infinity" not in encoded
    assert "NaN" not in encoded


def test_payload_single_shape():
    analysis = analyze(LLAMA, Q4, Hardware(32, 12), 8192)
    payload = payload_single(analysis)

    assert payload["tool"] == "quantfit"
    assert payload["result"]["quantization"]["name"] == "Q4_K_M"
    assert payload["model"]["key"] == "llama3-8b"
