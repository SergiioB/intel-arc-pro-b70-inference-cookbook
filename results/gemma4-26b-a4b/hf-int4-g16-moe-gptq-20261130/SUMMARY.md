# Gemma-4-26B-A4B-it MoE Full-H GPTQ in HF-INT4-G16 v2 (2026-11-30)

Sanitized public receipt bundle for the Full-H GPTQ export of `google/gemma-4-26B-A4B-it` into `hf_int4_g16/2`, measured on one Intel Arc Pro B70 at a 230 W cap. Hostnames, private absolute paths, PCI addresses, device-node names, hardware-monitor node names, render-group numeric IDs, and private IP addresses were removed. The measurements themselves were not edited.

This is the first MoE model in the HF-INT4-G16 v2 generation. It carries the offline causal-KL gate, a bit-for-bit checkpoint verification, native serving coverage, a deterministic quality battery, and a live depth ladder. It does **not** carry a clean quality pass: the deterministic battery lands at 20/26 and the served-versus-offline PPL parity gate fails.

## Measured shape

| Field | Value |
|---|---|
| Base model | `google/gemma-4-26B-A4B-it` revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, 12 files verified against the hub (both safetensors SHA-256 matched) |
| Architecture | `Gemma4ForConditionalGeneration`, 30 layers (5 full-attention at indices 5/11/17/23/29, 25 sliding), hidden 2,816, intermediate 2,112, 128 experts with expert intermediate 704, `attention_k_eq_v=true` so the full-attention layers carry no `v_proj` |
| Export | `hf_int4_g16/2 (xe2_dpas_native_v1)`, quantizer `full_h_uncentered_gptq_v1`, 5 shards |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` |
| Plugin | out-of-tree `hf_int4_g16_xpu` staging tree with the MoE-GPTQ path; no published tag at measurement time |
| GPU | one Intel Arc Pro B70, 230 W cap |
| Serving shape | concurrency 1, `--max-model-len 32768`, `--max-num-seqs 8`, `--gpu-memory-utilization 0.9`, `--kv-cache-dtype fp8`, prefix cache disabled, chunked prefill on, tool parser `gemma4`; XPU graphs on (`enforce_eager=False`, `cudagraph_mode=FULL_AND_PIECEWISE`, from `server_full_w9.log`) |
| Speed sampling | temperature 1.0, top-p 0.95, top-k 64, 256 output tokens, seed base 4242 |
| Quality battery | schema `eval-diff-and-tools/2`, greedy, seed 4242, battery sha256 `81922b3a4a0aad6efcd38c125ff6fca94acbd7848baa15672cad0f48cb1464df` |

## MoE Full-H GPTQ: cost and solver split

| Field | Value |
|---|---|
| Wall clock | 7,827 s (**2 h 10 min**) for 30 layers at a 34.17 GiB peak RSS |
| Card energy | 223,385 J = **0.062 kWh** |
| Quantized units | 205 dense linear modules + 11,520 expert matrices = 11,725 packed projections |
| Solved with `gptq_default` | **8,896** matrices (205 dense + 8,691 expert) |
| Cold-expert RTN fallback | **2,829** expert matrices from **943** of 3,840 experts below the routed-token threshold |
| Cold-expert threshold | `--min-expert-tokens 2816` (`max(64, hidden_size)`), per layer |
| Solver stability guard | **0** trigger events across all 30 layers; no `[GUARD]` line in the run log |
| Damping by group | `attn_in` 0.05, `attn_out` 0.05, `mlp_in` 0.10, `mlp_down` 0.35 |
| Expert Hessian (FP64) | 8.035 GiB per layer at the maximum |

The RTN fallback is not hidden: a MoE with 128 experts and a 512×512 calibration corpus routes very few tokens to most experts, so 943 experts could not support a GPTQ solve and were quantized RTN instead. Every downstream number therefore describes a mixed GPTQ/RTN artifact, not a fully GPTQ one.

## Gate 1 — offline causal KL against RTN and BF16

| Arm | WT2 KL | WT2 PPL | WT2 top-1 | Code KL | Code PPL | Code top-1 | OOD-chat KL | OOD-chat PPL | OOD top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 reference | 0 | 723.08 | 100.00% | 0 | 48.95 | 100.00% | 0 | 7,257.85 | 100.00% |
| RTN W4A16 | 1.34924 | 581.61 | 61.74% | 0.67178 | 58.67 | 72.46% | 2.62515 | 7,326.60 | 54.48% |
| V2 GPTQ W4A16 | **0.88975** | 901.92 | 68.35% | **0.41468** | 49.47 | 79.89% | **1.13041** | 7,528.65 | 67.56% |
| V2 GPTQ W4A8 | 0.91179 | 891.10 | 67.86% | 0.48462 | 53.95 | 78.23% | 1.22052 | 9,285.88 | 66.61% |

Against RTN W4A16, V2 GPTQ W4A16 reduces KL by **34.1% on WT2, 38.3% on code, and 56.9% on out-of-distribution chat**; V2 GPTQ W4A8 reduces it by 32.4%, 27.9%, and 53.5%. The paired 95% block-bootstrap intervals exclude zero on all three domains:

| Comparison | Domain | Delta KL | 95% block CI | P(A < B) | Gate |
|---|---|---:|---:|---:|---|
| V2 W4A16 − RTN | WT2 | −0.45949 | [−0.58947, −0.32861] | 1.000 | PASS |
| V2 W4A16 − RTN | code | −0.25710 | [−0.30699, −0.21077] | 1.000 | PASS |
| V2 W4A16 − RTN | OOD chat | −1.49474 | [−1.66752, −1.32624] | 1.000 | PASS |
| V2 W4A8 − RTN | WT2 | −0.43745 | [−0.56454, −0.30870] | 1.000 | PASS |
| V2 W4A8 − RTN | code | −0.18716 | [−0.25099, −0.12451] | 1.000 | PASS |
| V2 W4A8 − RTN | OOD chat | −1.40463 | [−1.57508, −1.23954] | 1.000 | PASS |
| V2 W4A8 − V2 W4A16 | WT2 | +0.02204 | [−0.02959, +0.07708] | 0.219 | not significant |
| V2 W4A8 − V2 W4A16 | code | +0.06993 | [+0.02129, +0.11959] | 0.004 | A8 worse |
| V2 W4A8 − V2 W4A16 | OOD chat | +0.09011 | [+0.04104, +0.13839] | 0.000 | A8 worse |

Calibration and evaluation do not overlap: 6-gram overlap is 0 for both evaluation corpora, the corpus is 512 × 512 tokens with 261,632 non-position-0 tokens, and both corpora carry published SHA-256 digests inside the KL receipt.

**PPL caveat.** This corpus is a raw, non-BOS 512-token stream, so the absolute PPL values (BF16 WT2 723.08, code 48.95) are not comparable to a model card's sliding-window perplexity. Compare arms inside this table only; the KL column is the decision variable, not the PPL column.

## Export and checkpoint verification

| Gate | Result |
|---|---|
| Export | 205 quantized linears, 748 copied tensors, 0 skipped linears, 0 bias-corr linears or matrices, 30 expert namespaces, 5 shards, **35,923** tensors written |
| Public checkpoint verification | **PASS: 35,923/35,923 tensor payloads and 10/10 non-weight files match bit-for-bit** |
| Native server coverage | 205 quantized linear modules and 30 packed MoE expert namespaces, **0** bias-corr modules, backend `native`, coverage verified before the first forward pass |
| Plugin Triton fallbacks | **0** |
| Attention backend | vLLM forces `TRITON_ATTN`, which is an attention-backend selection for the checkpoint's heterogeneous head dimensions (256 sliding / 512 full), not a fallback of the HF-INT4-G16 linear kernels |

## Served versus offline PPL: the parity gate fails

The offline causal-KL simulator's W4A8 path is not a faithful predictor for this MoE:

| Domain | Served PPL | Offline V2 W4A8 | Relative delta | Gate (tolerance 1%) |
|---|---:|---:|---:|---|
| WT2 | 791.38 | 891.10 | **11.19%** | **FAIL** |
| code | 56.71 | 53.95 | **5.12%** | **FAIL** |

The direction differs by domain — served WT2 perplexity is *lower* than the simulator's, served code perplexity is *higher* — so this is not a single scale factor and the cause is recorded as **unexplained**. Consequences: the offline W4A8 KL rows above describe the simulator, not the served engine, and no live-KL claim is made here.

## Deterministic quality battery: 20 of 26

| Category | Passed | Total |
|---|---:|---:|
| code | 2 | 2 |
| exact | 3 | 5 |
| logprob | 4 | 4 |
| multiturn | 3 | 3 |
| tool | 8 | 12 |
| **Total** | **20** | **26** |

All six failures, verbatim:

- `exact.arith.sumsq384`: expected `18948160`, response `18773120`.
- `exact.string.transform`: expected `k821_NDG-dirbyH`, response `k128_NDG-dirbyH`.
- `tool.calendar.array_exact`: parsed tool call matched exactly; post-tool synthesis was missing required value `evt-8842`.
- `tool.loan.preserve_numbers`: parsed tool call matched exactly; post-tool synthesis was missing required values `1820.44` and `usd`.
- `tool.ticket.nested_metadata`: parsed tool call matched exactly; post-tool synthesis was missing required value `open`.
- `tool.currency.string_number_date`: parsed tool call matched exactly; post-tool synthesis was missing required value `1.0774`.

Every one of the four tool failures is a synthesis failure after a correct call, not an argument or schema error. Structured tool calling works on this artifact; carrying the tool result through to the final answer is where it fails.

## Live depth ladder

| Depth | Prompt tokens | n | TTFT s | TTFT-derived prefill tok/s | Decode tok/s | Request energy J | J per output token |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 71 | 3 | 0.071 | 1,004.6 | **78.49** | 556.8 | 2.18 |
| 8K | 7,271 | 3 | 18.844 | 385.9 | **24.18** | 5,275.0 | 20.61 |
| 32K | 28,766 | 3 | 234.95 | 122.4 | **10.90** | 51,757.1 | 202.2 |

Energy is per whole request, so it includes prefill; the 32K row is dominated by a 235 s prefill. End-of-request card temperature was 65–67 °C. TTFT-derived prefill is `usage.prompt_tokens / TTFT` and is not isolated engine-native prefill.

The drop from 78.49 to 24.18 tok/s between 0K and 8K has an **unexplained** cause. The cookbook's Exp 21 measured 55.60 tok/s at 8,133 prompt tokens on the same model and card (plugin v0.2.0, XPU graphs on, a different artifact), so 24.18 at 7,271 tokens is about 2.3x slower at a shallower depth. Both runs had XPU graphs on (this run: `enforce_eager=False`, `FULL_AND_PIECEWISE` in `server_full_w9.log`). fp8 KV through `TRITON_ATTN`, the different artifact, and the plugin MoE path change since v0.2.0 were not isolated. Do not read the 0K rate as this route's depth behaviour.

### Host-perturbation disclosure

The live phase ran 16:40:41Z–17:03:05Z. One niced CPU core plus a series of short (14 s) container runs occupied the host inside that window: the served-PPL attempt (16:47:07Z) and the deterministic battery (16:48:21Z) fall inside the 16:44:32Z–16:53:25Z interval, and the depth ladder finished at 17:03:04Z, inside the declared 16:56Z–17:14Z interval. The GPU was not shared. Treat the live rates and the battery as possibly perturbed on the CPU side, and the PPL parity failure as unexplained rather than explained by contention.

## Files in this bundle

- `moe_gptq_kl_sanitized.json` — the complete offline causal-KL receipt: per-arm results, paired bootstrap CIs, per-layer weight SQNR, per-module solver mode, guard state, corpus digests.
- `moe_gptq_run_log_sanitized.txt` — the 30-layer GPTQ run log with per-layer cold-expert counts and guard state.
- `export_and_verify_sanitized.json` — base-model file verification, export summary, public checkpoint verification, native coverage, and serve shape.
- `eval_diff_and_tools_sanitized.json` — the full 26-item battery with prompts, raw responses, parsed calls, and failure details.
- `depth_speed_sanitized.json` — raw depth cells including energy and end temperature.
- `served_ppl_sanitized.json` — served-versus-offline PPL comparison and its gate result.

## Source receipt digests

These SHA-256 values identify the unsanitized measurement receipts used to create this bundle. The unsanitized receipts remain private because they contain host-local paths and device identifiers.

| Source receipt | SHA-256 |
|---|---|
| `v2_gptq_kl.json` | `3b8d137ee43773475f9aad465a68018f6bbd4fd1fce39c4de895b7b7cbd0b702` |
| `gemma4_moe_gptq.log` | `1af46a6ac1db7e181e9bda1194deb3f6de48f3e625176470c081223771f3469f` |
| `export.log` | `32d4c5d60eb652618424e08da6f52194d2e12411be09864c1048a62fcac83d9d` |
| `public_verifier.log` | `9e365a8b6afae0f2c55df8db34eac32b97c566e6dd7be7a8aac78016fa6e48ac` |
| `eval_gemma4_moe_v2.json` | `725537f9164c10f05a92b8a7a2bd84fc382573facf2ed478495464e67fb5164c` |
| `depth_speed_gemma4_v2.json` | `2a77a351e212369f73461c623a3d13f763b85059fd8c78b42c051bf2ad3750c8` |
| `served_ppl.json` | `ff9aaeafe3ebe5f3944a75140b5ee5f852fd75e542007f752beae84e231fc09d` |
| `served_ppl.log` | `8c21666d37a391e4125cd976ccd4fffdec87f8d1003a8234df5e27bb0f978391` |
| `server_full_w9.log` | `1124a3f9875ea91ec66a2a84d9b3b9dcf879a7ecf726ba60e0366bdd87ddeac3` |
| `gemma4_download_status.json` | `7f0a38296de20fe66e837f9ff437fa5dfe22deffb67d347d44ddf86cda449abc` |
| `gemma4_file_verification.json` | `5d37f13242571c9042f97710836cb58e75fd26c384c45a668fd2b0178636868e` |

## Claim boundary

These are one-host measurements on one Intel Arc Pro B70 at a 230 W cap, single stream, one artifact.

Established: the Full-H GPTQ solve reduces offline causal KL against RTN on three domains with paired CIs excluding zero; the exported checkpoint is bit-verified; all 205 linear modules and 30 expert namespaces serve on the native backend with zero plugin Triton fallbacks.

Not established: that this artifact is better than another route on task quality (20/26 is not a clean pass and has no per-item diff against an incumbent); that the offline W4A8 simulator predicts the served engine (it does not, and the cause is unexplained); that the 0K rate describes deep-context behaviour; any B60, cross-hardware, other-family, or general-format claim. The RTN fallback on 943 cold experts is part of the artifact, not a variant of it.
