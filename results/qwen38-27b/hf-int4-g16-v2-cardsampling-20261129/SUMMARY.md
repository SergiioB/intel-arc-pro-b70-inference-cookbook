# HF-INT4-G16 v2 Wave-2 card-sampling validation (2026-11-29)

Sanitized public receipt bundle for `Qwen3.8-27B-HF-INT4-G16-GPTQ` on one Intel Arc Pro B70 at a 230 W cap. Hostnames, private absolute paths, PCI addresses, device-node names, hardware-monitor node names, render-group numeric IDs, and private IP addresses were removed. The measurements themselves were not edited.

## Measured shape

| Field | Value |
|---|---|
| Model | `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` revision `e7565b005d3e994f5068192848e1d5939428e6ca` |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` |
| Plugin | `vllm-hf-int4-g16-xpu` candidate commit `8b6c4b78183af6f2041c046245554d861e82c4b8` |
| GPU | one Intel Arc Pro B70, 230 W cap |
| Context shape | `--max-model-len 131584`, depths 0 / 8K / 32K / 128K, output 512 tokens |
| Serving shape | concurrency 1, `--max-num-seqs 4`, `--gpu-memory-utilization 0.95`, `--max-num-batched-tokens 8192`, `--kv-cache-dtype fp8`, prefix cache disabled |
| Public speed sampling | model-card thinking sampling: temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, presence penalty 0.0, repetition penalty 1.0, thinking enabled |
| Repetitions | n=3 for serial and probabilistic-MTP2 card-sampling arms; n=1 greedy arms are exactness diagnostics only |

## Phase A — plugin and kernel gates

| Gate | Result |
|---|---|
| Full GPU pytest | **787/787 passed**, 15 warnings, 339.83 s, exit 0 |
| Targeted v0.3.0 GPU tests | 39 passed, 64 deselected, exit 0 |
| Named M-row + wide-K confirmations | 15 passed, 88 deselected |
| A1 bit exactness | **PASS, 9/9 shape/M cells** bit-exact against v0.2.0 on fixed inputs at production shapes M=1/2/4 |

A1 bit-exact cells: `attn_q` M=1/2/4, `mlp_down` M=1/2/4, and `mlp_up` M=1/2/4. The full per-cell hashes are in `phaseA_v030_summary_sanitized.json`.

### M=8 W4A16 regression finding

The same-session kernel probe found the new v0.3.0 M=8 W4A16 rows materially slower than the recorded v0.2.0 M=8 comparator rows:

| Shape | M | v0.2.0 steady us | v0.3.0 steady us | time delta | receipt mode labels |
|---|---:|---:|---:|---:|---|
| `attn_q` | 8 | 129.27 | 144.46 | +11.7% | w4a8 -> w4a16 |
| `mlp_down` | 8 | 164.06 | 253.16 | +54.3% | w4a8 -> w4a16 |
| `mlp_up` | 8 | 133.65 | 204.67 | +53.1% | w4a8 -> w4a16 |

Important boundary: the v0.2.0 M=8 comparator rows are labeled `w4a8` in the raw receipts, while the v0.3.0 M=8 rows are labeled `w4a16`. This is therefore a coverage/regression finding for the new W4A16 M=8 path, not a pure same-mode kernel comparison. These are kernel microbenchmarks, not serving throughput claims.

## Phase B — fixed 128K depth ladder at card sampling

Rates below are medians over n=3 measured repetitions per depth. TTFT-derived prefill is `prompt_tokens / TTFT`; it is not isolated engine-native prefill.

### Serial, thinking model-card sampling

| Depth | n | Decode tok/s | TTFT s | TTFT-derived prefill tok/s | Decode W | Decode J/token |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3 | **30.86** | 0.140 | 771.4 | 230.2 | 7.460 |
| 8K | 3 | **29.64** | 3.392 | 2363.2 | 229.5 | 7.744 |
| 32K | 3 | **27.66** | 18.213 | 1789.5 | 229.7 | 8.304 |
| 128K | 3 | **22.15** | 148.899 | 879.1 | 229.7 | 10.373 |

### MTP2 probabilistic speculation, thinking model-card sampling

| Depth | n | Decode tok/s | TTFT s | TTFT-derived prefill tok/s | Decode W | Decode J/token |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3 | **45.98** | 0.154 | 701.3 | 230.5 | 5.011 |
| 8K | 3 | **43.04** | 3.492 | 2295.5 | 229.3 | 5.327 |
| 32K | 3 | **39.91** | 18.909 | 1723.6 | 229.5 | 5.751 |
| 128K | 3 | **30.94** | 156.527 | 836.2 | 229.6 | 7.421 |

### B3 honest negative: speculation is not lossless at 8K and deeper

Greedy drafted-vs-serial equality was tested in paired cells at the same server configuration. Visible-output SHA-256 matched at depth 0 and failed at 8K, 32K, and 128K; reasoning SHA-256 matched in all four pairs. The exact record is **1/4 paired cells exact**. The deterministic 40-item canary outcome was the same for both greedy arms, **33/40 == 33/40**, but that does not repair the failed drafted==serial control.

Therefore the MTP2 probabilistic rates above are explicitly **lossy at >=8K** and must not be promoted as lossless speculative decoding. The n=1 greedy rates in the raw receipt are exactness diagnostics only and are not public speed claims.

## Phase C — quality head-to-head output diff

| Comparison | Baseline passed | HF-INT4-G16 v2 passed | Broken | Fixed | McNemar exact p | Mean top-k KL surrogate | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| v2 vs shipped GPTQ-G128 | 22/26 | **22/26** | 1 | 1 | 1.000000 | 0.002992 | FAIL because one regression exists |
| v2 vs EXL3 4.00 bpw, MTP off | 21/26 | **22/26** | 0 | 1 | 1.000000 | 0.001666 | PASS |

Against GPTQ-G128 the broken ID was `multiturn.state.counter`; the fixed ID was `tool.currency.string_number_date`. Against EXL3 4.00 bpw there were no broken IDs and the fixed ID was `tool.reminder.nested_recurrence`. Full verbatim mismatch diffs are in `diff_v2_vs_gptq_sanitized.md` and `diff_v2_vs_exl3_sanitized.md`.

## Files in this bundle

- `phaseA_v030_summary_sanitized.json` — compact machine-readable Phase A summary.
- `phaseA_v030_gpu_pytest_sanitized.log` — sanitized full 787/787 GPU pytest receipt.
- `phaseB_v2_128k_cardsampling_sanitized.json` — complete sanitized raw depth-ladder cells and greedy equality pairs.
- `diff_v2_vs_gptq_sanitized.md` — human-readable v2/GPTQ-G128 paired output diff.
- `diff_v2_vs_exl3_sanitized.md` — human-readable v2/EXL3 paired output diff.

## Source receipt digests

These SHA-256 values identify the unsanitized measurement receipts used to create this bundle. The unsanitized receipts remain private because they contain host-local paths and device names.

- `phaseB_v2_128k_cardsampling.json` SHA-256 `67fffe04023e277a33da09254b1f1fb3665ced0c3d9446ae9e645a2248579cea`
- `diff_v2_vs_gptq.md` SHA-256 `2218da9cd0e5e8366a7cd9aa7d7b0e5f61f9a0d85bb18246d6d416d9d08b1198`
- `diff_v2_vs_exl3.md` SHA-256 `629147fd0beef8d012bfc1e7790cfc8c4ee0bfc7f1cb1a5619158cf5d033bd42`
- `phaseA_a1_bitexact.json` SHA-256 `aadd534526992bb76e85f417341dd9d48f05a5a9ab628b832374acd6f05913a7`
- `phaseA_v030_gpu_pytest.log` SHA-256 `f59b3582babebc6bfba09ee4e12f2452fb50faf8e7e9c1fbe032a54dce86d270`

## Claim boundary

These are one-host official-lab measurements on one Intel Arc Pro B70. They are not B60 results, not cross-hardware claims, not a general quantization-format claim, and not evidence of lossless speculative decoding. Greedy or thinking-off cells in the raw receipt are exactness diagnostics only.
