# QuantFit Status

**Status:** Working, tested, and ready for local use.
**Date:** 2026-11-25

## What was built

QuantFit is a dependency-free Python CLI that estimates GGUF model memory use and context-window headroom, then explains the result in plain English.

### Core estimates

- **Weights:** parameters x bits-per-weight, or the exact size of a real GGUF file.
- **KV cache:** layers, KV heads, head dimension, context length, and KV element type. Per-layer KV head arrays from GGUF metadata are summed correctly.
- **Runtime overhead:** a flat 1.0 GB on GPU and 0.6 GB on CPU.
- **Usable memory:** user-supplied RAM/VRAM minus configurable OS and desktop reserves.
- **Fit verdicts:** full GPU offload, partial GPU offload, CPU-only, or does-not-fit.
- **Context headroom:** maximum context at the current placement, spare tokens at the requested context, and a rebalanced maximum for partial offload when moving more layers to the CPU would allow a longer context.

### Inputs and outputs

- **Hardware input:** `--ram`, `--vram`, `--unified-memory`, `--os-reserve`, and `--vram-reserve`.
- **Model input:** 11 built-in presets, custom architecture flags, or a real `.gguf` file.
- **Quantizations:** `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, and `F16`; the headline trio is `Q4_K_M`, `Q5_K_M`, and `Q8_0`.
- **Output:** warm plain-English reports and machine-readable JSON with a `source` block.
- **Auto mode:** prefers full GPU over partial over CPU, then picks the highest-quality quant that fits the requested context.

### Real GGUF support

`--gguf PATH` reads the GGUF header, metadata, and tensor dimensions without reading tensor data:

- Architecture, layer count, attention heads, KV heads, head dimension, and trained context length.
- Exact file size on disk, used instead of the estimated weight size.
- Parameter count from tensor dimensions, and therefore the measured bits per weight.
- Quantization name detected from the filename when present.
- Warnings for split GGUF shards and missing/derived metadata.
- GGUF versions 2 and 3 are supported.

### Project files

- `README.md` with beginner-friendly setup, GGUF usage, verdict explanations, examples, troubleshooting, and limitations.
- MIT `LICENSE` with the exact copyright line.
- `pyproject.toml`, `.gitignore`, `STATUS.md`, and a pytest suite.
- No API keys, no network calls at runtime, no telemetry, no personal data, and no CI workflow files.

## How to run it

```bash
cd ollama-quant-fit-calculator-cli
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

# Default model, automatic quantization
quantfit --ram 32 --vram 12

# Specific model and quant
quantfit --model llama3-8b --quant Q4_K_M --ram 32 --vram 12

# Read a real GGUF file
quantfit --gguf ./models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --ram 16 --vram 8

# Compare every built-in quantization
quantfit --model qwen2.5-7b --all-quants --ram 16 --vram 8

# Unified memory (Apple Silicon and similar)
quantfit --model llama3-8b --ram 16 --unified-memory

# Custom architecture
quantfit --params 7 --layers 32 --kv-heads 8 --head-dim 128 --ram 16 --vram 0

# JSON output
quantfit --ram 32 --vram 12 --json

# Discovery and help
quantfit --list-models
quantfit --list-quants
quantfit --help
```

It also runs without installation:

```bash
python -m quantfit --ram 32 --vram 12
```

## Verification results

Verified on Python 3.13.5 in this workspace:

- `python -m compileall -q quantfit tests` -> clean.
- `python -m pytest` -> **65 passed**.
- `python -m pytest` inside a fresh virtual environment with an editable install -> **65 passed**.
- `ruff check quantfit tests` -> **All checks passed**.
- `flake8 --max-line-length=100 quantfit tests` -> **clean**.
- `python -m pip wheel . --no-deps -w dist/` -> built `quantfit-0.1.0-py3-none-any.whl` successfully.
- Wheel contents include all package modules and the MIT license.
- Installed the wheel into a clean virtual environment; `quantfit --version` reports `0.1.0` and JSON output parses cleanly.
- End-to-end synthetic GGUF test: `--gguf` read metadata, exact size, parameter count, derived bits per weight, and produced a text report and JSON.
- Smoke test ran **1,155 analyses** across all model presets, all quantizations, and seven hardware profiles at three context lengths without errors or invariant violations.
- Example: Llama 3 8B at Q4_K_M with 32 GB RAM and 12 GB VRAM reports a full-GPU fit at about 6.94 GB, a maximum context of 41,059 tokens at the current split, and 32,867 spare tokens at the requested 8,192.
- Example: Llama 3 8B at Q8_0 with 16 GB RAM and 8 GB VRAM reports partial offload (20 of 32 layers on the GPU), about 11.2 GB total, 11,200 tokens at the current split, and up to 83,610 tokens if more layers move to the CPU.

## Known gaps

- These are **planning estimates**, not benchmarks. Actual memory use varies with runtime, batch size, flash-attention settings, mmap behavior, drivers, and the desktop environment.
- **No hardware auto-detection.** The user supplies RAM/VRAM, which keeps the tool portable and scriptable.
- **GGUF v1 is unsupported.** Versions 2 and 3 are covered.
- **Split GGUF files are only partially supported.** The shard is detected and flagged, but file size and parameter count cover only that shard, not the full multi-part model.
- **GGUF tests use synthetic files.** The parser is tested against generated metadata and malformed inputs, not a real multi-gigabyte model file in this repository.
- **Measured GGUF bits per weight include file overhead.** The value is derived from total file size, so metadata and alignment can make it slightly different from the nominal quant label.
- **Flat overhead model.** GPU overhead is assumed to be 1.0 GB and CPU overhead 0.6 GB. Very large contexts or unusual runtimes may need more.
- **Partial-offload layer count is approximate.** It divides free VRAM across weights and KV cache proportionally; real runtimes may choose a slightly different split.
- **Rebalanced context assumes you can change the GPU layer count** in your runtime. The reported maximum at the current split is the safer number for a fixed configuration.
- **Decimal GB only.** The tool uses 1 GB = 1,000,000,000 bytes, matching hardware marketing; OS tools may show GiB, which looks smaller.
- **Mixture-of-experts planning uses total parameters**, because all experts must be loaded. Active parameters are shown for context but are not used for memory sizing.
- **Model preset list is finite.** Custom flags cover other dense architectures; unusual attention layouts may need manual care.
- **No Ollama, llama.cpp, or server integration.** QuantFit is a standalone calculator and does not launch models or read runtime telemetry.
- **Not published.** No remote repository was created, and nothing was pushed or packaged for public distribution.
