# QuantFit

**Will this GGUF model actually fit on your computer, and how much context can you use?**

QuantFit is a small, local-first command-line tool that answers those questions in plain English. You tell it your RAM, VRAM, model size, and quantization. It estimates the weights, KV cache, and runtime overhead, then tells you whether the model will run fully on the GPU, with partial offload, on the CPU only, or not at all. It also estimates your maximum context window and gives you JSON when you want to script it.

No API keys. No network calls. No telemetry. Just arithmetic you can inspect.

Built and maintained by **Asdale Dynamics, LLC**.

## Quick start

```bash
cd ollama-quant-fit-calculator-cli
python -m pip install -e ".[dev]"
quantfit --ram 32 --vram 12
```

You can also run it without installing:

```bash
python -m quantfit --ram 32 --vram 12
```

The default model is Llama 3 / 3.1 8B, the default context is 8,192 tokens, and the default quantization is `auto` (QuantFit picks a sensible quant for your hardware).

### A complete example

```bash
quantfit --model llama3-8b --quant Q4_K_M --ram 32 --vram 12
```

```text
QuantFit - GGUF memory & context estimator
==========================================
Model:        Llama 3 / 3.1 8B (8.0B parameters, 32 layers)
Quantization: Q4_K_M (~4.85 bits/weight, good)
Hardware:     32.0 GB RAM, 12.0 GB VRAM
Usable:       30.00 GB RAM, 11.25 GB VRAM
Context:      8,192 tokens (f16 KV cache)

Memory estimate
---------------
  Weights ............  4.87 GB
  KV cache ...........  1.07 GB
  Runtime overhead ...  1.00 GB
  Total needed .......  6.94 GB

Verdict: Full GPU offload
Full GPU offload. Llama 3 / 3.1 8B at Q4_K_M needs about 6.94 GB, and your
11.25 GB usable VRAM can hold it. This is the fast, simple setup. You have
roughly 4.31 GB to spare, so there is room for a longer context or a
higher-quality quant.

Estimated max context: 41,059 tokens (model maximum: 131,072)
Context headroom: about 32,867 tokens to spare at the requested context.
```

## Common commands

```bash
# Compare every built-in quantization
quantfit --model qwen2.5-7b --all-quants --ram 16 --vram 8

# Big model, specific quant, longer context
quantfit --model llama3-70b --quant Q4_K_M --ram 64 --vram 24 --context 16384

# Apple Silicon or another unified-memory machine
quantfit --model llama3-8b --ram 16 --unified-memory

# A custom architecture
quantfit --params 7 --layers 32 --kv-heads 8 --head-dim 128 --ram 16 --vram 0

# Machine-readable output
quantfit --ram 32 --vram 12 --json

# See what is built in
quantfit --list-models
quantfit --list-quants
```

## Options

| Option | Meaning |
| --- | --- |
| `--model KEY` | Model preset key (default: `llama3-8b`). |
| `--quant NAME` | `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `F16`, or `auto` (default). |
| `--all-quants` | Compare all built-in quantizations. |
| `--context N` | Requested context window in tokens (default: 8192). |
| `--kv-type TYPE` | KV cache element type: `f16` (default), `q8_0`, or `q4_0`. |
| `--ram GB` | System RAM in GB. Required for a report. |
| `--vram GB` | GPU VRAM in GB. Defaults to 0 (CPU-only estimate). |
| `--unified-memory` | Treat RAM and VRAM as one shared pool. |
| `--os-reserve GB` | RAM kept for the OS and other apps (default: 2.0). |
| `--vram-reserve GB` | VRAM kept for the display/desktop (default: 0.75). |
| `--json` | Print JSON instead of the text report. |
| `--params`, `--layers`, `--heads`, `--kv-heads`, `--head-dim`, `--hidden`, `--max-context` | Describe a custom model instead of using a preset. |
| `--list-models`, `--list-quants` | List presets and exit. |

## How the estimate works

Everything is deliberately simple and transparent:

1. **Weights** = `parameters (billions) × bits per weight ÷ 8`.
   A 7B model at Q4_K_M (~4.85 bits/weight) is about `7 × 4.85 ÷ 8 = 4.24 GB`.
2. **KV cache** = `2 × layers × KV heads × head dimension × context tokens × bytes per element`.
   The `2` is for the key and value tensors. Grouped-query attention is handled by using the model's smaller KV-head count. FP16 KV cache uses 2 bytes per value; `q8_0` uses about 1.06; `q4_0` uses about 0.56.
3. **Runtime overhead** is a flat estimate: 1.0 GB on the GPU and 0.6 GB on the CPU for the runtime, buffers, and compute graph.
4. **Reserves** keep the OS and desktop usable. By default QuantFit leaves 2 GB of RAM and 0.75 GB of VRAM alone.
5. **Placement** is chosen from the requested context:
   - **Full GPU offload** if weights + KV + GPU overhead fit in usable VRAM.
   - **Partial GPU offload** if some layers fit in VRAM and the rest fit in RAM.
   - **CPU only** if it fits in RAM but not VRAM.
   - **Does not fit** if no combination of VRAM and RAM can hold the weights, KV cache, and overheads.
6. **Maximum context** is solved from the memory left after weights and overhead for the chosen placement (full GPU, partial offload, or CPU), then capped at the model's published maximum.

Partial offload estimates how many whole layers fit on the GPU by dividing the free VRAM across the weights and KV cache. Real runtimes may place layers a little differently.

## Model presets

| Key | Model | Params | Layers | Max context |
| --- | --- | ---: | ---: | ---: |
| `llama3.2-1b` | Llama 3.2 1B | 1.24B | 16 | 131,072 |
| `llama3.2-3b` | Llama 3.2 3B | 3.21B | 28 | 131,072 |
| `llama3-8b` | Llama 3 / 3.1 8B | 8.03B | 32 | 131,072 |
| `llama3-70b` | Llama 3 / 3.1 70B | 70.55B | 80 | 131,072 |
| `mistral-7b` | Mistral 7B | 7.24B | 32 | 32,768 |
| `qwen2.5-7b` | Qwen2.5 7B | 7.62B | 28 | 32,768 |
| `qwen2.5-14b` | Qwen2.5 14B | 14.77B | 48 | 32,768 |
| `qwen2.5-32b` | Qwen2.5 32B | 32.76B | 64 | 32,768 |
| `gemma2-9b` | Gemma 2 9B | 9.24B | 42 | 8,192 |
| `phi3-mini` | Phi-3 Mini | 3.82B | 32 | 4,096 |
| `mixtral-8x7b` | Mixtral 8x7B (MoE) | 46.7B | 32 | 32,768 |

Run `quantfit --list-models` for the live list. Use the custom flags if your model is not listed.

## Quantizations

| Name | Bits/weight | Quality | Best for |
| --- | ---: | --- | --- |
| `Q4_K_M` | ~4.85 | Good | The usual first choice. Best size-to-quality balance. |
| `Q5_K_M` | ~5.67 | Better | A little sharper when you have memory to spare. |
| `Q6_K` | ~6.56 | Very good | Close to original quality, noticeably larger. |
| `Q8_0` | ~8.50 | Excellent | Near-lossless when memory is plentiful. |
| `F16` | 16.0 | Reference | Full 16-bit weights; mostly for comparison. |

The three headline quantizations are `Q4_K_M`, `Q5_K_M`, and `Q8_0`. `auto` prefers the best placement (full GPU, then partial offload, then CPU-only), and within that placement picks the highest-quality of those three that fits your requested context.

## JSON output

```bash
quantfit --model llama3-8b --quant Q4_K_M --ram 32 --vram 12 --json
```

```json
{
  "tool": "quantfit",
  "version": "0.1.0",
  "model": { "name": "Llama 3 / 3.1 8B", "parameters_b": 8.03, "...": "..." },
  "hardware": { "ram_gb": 32.0, "vram_gb": 12.0, "usable_vram_gb": 11.25, "...": "..." },
  "requested_context_tokens": 8192,
  "kv_cache_type": "f16",
  "result": {
    "quantization": { "name": "Q4_K_M", "bits_per_weight": 4.85, "...": "..." },
    "memory": { "weights_gb": 4.868, "kv_cache_gb": 1.074, "total_needed_gb": 6.942, "...": "..." },
    "fit": { "status": "full_gpu", "fits": true, "max_context_tokens": 41059, "context_fits": true, "...": "..." },
    "recommendation": "Full GPU offload. ...",
    "warnings": []
  }
}
```

With `--all-quants`, the top-level key is `results` (a list) instead of `result`.

## Testing

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The test suite covers the memory math, fit statuses, context solving, auto-quant selection, custom models, unified memory, and both text and JSON CLI output.

## Limitations

- These are **estimates for planning**, not benchmarks. Real memory use varies by runtime, batch size, flash-attention settings, mmap behavior, drivers, and the desktop environment.
- Sizes use **decimal GB** (1 GB = 1,000,000,000 bytes), matching how hardware is usually sold. Your OS may report GiB, which looks smaller.
- QuantFit does **not** detect your hardware. You supply the numbers, which keeps the tool portable and scriptable.
- Mixture-of-experts models need memory for **all** experts, so QuantFit plans around total parameters rather than active parameters.
- Context estimates assume the KV cache is the only thing growing with context. Very long prompts also need temporary compute buffers.
- The model presets use public architecture details and typical GGUF bits-per-weight values. For a custom model, supply your own layer and head counts.

## License

MIT License. See [LICENSE](LICENSE).

Copyright (c) 2026 Asdale Dynamics, LLC.

QuantFit is built by **Asdale Dynamics, LLC** for beginner-friendly, local-first AI education and practical tools. Learn more about the LLC's books and guides at [dylanasdale.github.io](https://dylanasdale.github.io).
