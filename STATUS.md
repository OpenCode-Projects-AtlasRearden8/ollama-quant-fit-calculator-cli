# QuantFit Status

**Status:** Working, tested, and ready for local use.
**Date:** 2026-11-25

## What was built

QuantFit is a dependency-free Python CLI that estimates GGUF model memory use and context-window headroom, then explains the result in plain English.

- **Memory estimates:** weights (parameters x bits-per-weight), KV cache (layers, KV heads, head dimension, context, and KV element type), runtime overhead, and OS/desktop reserves.
- **Fit verdicts:** full GPU offload, partial GPU offload, CPU-only, or does-not-fit.
- **Context headroom:** estimated maximum context for the chosen placement, capped at the model's published maximum, plus spare-token counts at the requested context.
- **Hardware input:** user-supplied RAM, VRAM, unified-memory mode, and custom reserves.
- **Quantizations:** `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, and `F16`, with the headline trio `Q4_K_M`, `Q5_K_M`, and `Q8_0`.
- **Model presets:** 11 common models (Llama 3.x, Mistral, Qwen2.5, Gemma 2, Phi-3, Mixtral), plus custom architecture flags.
- **Output:** warm, plain-English reports and machine-readable JSON.
- **Auto mode:** prefers full GPU over partial over CPU, then picks the highest-quality quant that fits the requested context.
- **Project files:** `README.md`, MIT `LICENSE`, `pyproject.toml`, `.gitignore`, and a pytest suite.
- **No keys, no network calls, no telemetry, no personal data, no CI workflow files.**

## How to run it

```bash
cd ollama-quant-fit-calculator-cli
python -m pip install -e ".[dev]"

# Default model, automatic quantization
quantfit --ram 32 --vram 12

# Specific model and quant
quantfit --model llama3-8b --quant Q4_K_M --ram 32 --vram 12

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

- `python -m pytest` -> **45 passed**.
- `python -m pytest` inside a fresh virtual environment with `pip install -e ".[dev]"` -> **45 passed**.
- `ruff check quantfit tests` -> **All checks passed**.
- `flake8 --max-line-length=100 quantfit tests` -> **clean**.
- Fresh virtual-environment editable install succeeded; the `quantfit` entry point reports `quantfit 0.1.0`.
- JSON output parses cleanly with `python -m json.tool`.
- Smoke test ran **1,155 analyses** across all model presets, all quantizations, and seven hardware profiles at three context lengths without errors or invariant violations.
- Example: Llama 3 8B at Q4_K_M with 32 GB RAM and 12 GB VRAM reports a full-GPU fit at about 6.94 GB, a maximum context of 41,059 tokens, and 32,867 spare tokens at the requested 8,192.
- Example: Llama 3 8B at Q8_0 with 16 GB RAM and 8 GB VRAM reports partial offload (20 of 32 layers on the GPU) and about 11.2 GB total across VRAM and RAM.

## Known gaps

- These are **planning estimates**, not benchmarks. Actual memory use varies with runtime, batch size, flash-attention settings, mmap behavior, drivers, and the desktop environment.
- **No hardware auto-detection.** The user supplies RAM/VRAM, which keeps the tool portable and scriptable.
- **No GGUF parsing.** The tool does not read a `.gguf` file's metadata or true file size; it uses parameter counts, architecture presets, and typical bits-per-weight values.
- **Flat overhead model.** GPU overhead is assumed to be 1.0 GB and CPU overhead 0.6 GB. Very large contexts or unusual runtimes may need more.
- **Partial-offload layer count is approximate.** It divides free VRAM across weights and KV cache proportionally; real runtimes may choose a slightly different split.
- **Partial-offload max context is conservative** because it keeps the GPU layer fraction fixed at the requested context rather than re-solving the split for longer contexts.
- **Decimal GB only.** The tool uses 1 GB = 1,000,000,000 bytes, matching hardware marketing; OS tools may show GiB, which looks smaller.
- **Mixture-of-experts planning uses total parameters**, because all experts must be loaded. Active parameters are shown for context but are not used for memory sizing.
- **Model preset list is finite.** Custom flags cover other dense architectures; unusual attention layouts may need manual care.
- **No Ollama, llama.cpp, or server integration.** QuantFit is a standalone calculator and does not launch models or read runtime telemetry.
- **Not published.** No remote repository was created, and nothing was pushed or packaged for distribution.
