# Nanbeige4.3-33B guarded HF-INT4-G16 v2 validation (2026-11-30)

Sanitized public receipt bundle for the guarded Full-H GPTQ `Nanbeige4.3-33B-HF-INT4-G16-GPTQ` export on one Intel Arc Pro B70 at a 230 W cap. Hostnames, private absolute paths, PCI addresses, device-node names, hardware-monitor node names, render-group numeric IDs, and private IP addresses were removed. The measurements themselves were not edited.

## Measured shape

| Field | Value |
|---|---|
| Source model | `Nanbeige/Nanbeige4.3-33B` revision `df919e1e2cf077a22204c78b6c826bf3db18bc08` |
| Export | `Nanbeige4.3-33B-HF-INT4-G16-GPTQ`, `hf_int4_g16/1 (xe2_dpas_native_v1)` |
| Architecture | `LlamaForCausalLM`, 52 decoder layers, 364 decoder linear modules |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` |
| Plugin | `vllm-hf-int4-g16-xpu` commit `f55e5472436e37b31b75999d81ead02e6737783c` |
| Quantizer | `full_h_uncentered_gptq_v1` |
| GPU | one Intel Arc Pro B70, 230 W cap |
| Serving shape | concurrency 1, `--max-model-len 36864`, `--max-num-seqs 4`, `--gpu-memory-utilization 0.9`, `--kv-cache-dtype fp8`, prefix cache disabled |
| Depth-bench sampling | model-card thinking sampling: temperature 0.6, top-p 0.95, `enable_thinking=true`, `preserve_thinking=false`, seed base 4242 |
| Depth-bench shape | depths 0 / 8K / 32K, 3 repetitions per depth, 512 maximum output tokens |

## Gate 1 — offline causal KL

Gate 1 **passed**; **364/364** modules quantized. Solver-mode counts were exactly `{"gptq_default": 364}`; non-default solver projections and guard triggers were both **0**. No `[GUARD]` log lines were emitted.

| Arm | WT2 KL | WT2 PPL | WT2 top-1 | Code KL | Code PPL | Code top-1 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 reference | 0 | 32.47255 | 100.00% | 0 | 6.62059 | 100.00% |
| RTN W4A16 | 0.12770642 | 32.13727 | 84.78% | 0.11947163 | 6.69549 | 88.55% |
| V2 GPTQ W4A16 | **0.04773477** | 33.71318 | 90.75% | **0.04581473** | 6.70735 | 92.47% |
| V2 GPTQ W4A8 | **0.06442728** | 34.62249 | 89.29% | **0.05382004** | 6.77954 | 91.88% |

Versus RTN W4A16, V2 GPTQ W4A16 reduced WT2 KL by **62.6%** and code KL by **61.7%**; V2 GPTQ W4A8 reduced WT2 KL by **49.6%** and code KL by **55.0%**. The paired 95% block-bootstrap confidence intervals exclude zero:

| Comparison | Domain | Delta KL | 95% block CI | Gate |
|---|---|---:|---:|---|
| V2 W4A16 - RTN | WT2 | -0.07997165 | [-0.09780069, -0.06365064] | PASS |
| V2 W4A16 - RTN | code | -0.07365689 | [-0.08582107, -0.06240182] | PASS |
| V2 W4A8 - RTN | WT2 | -0.06327914 | [-0.08059784, -0.04700311] | PASS |
| V2 W4A8 - RTN | code | -0.06565159 | [-0.07769806, -0.05449202] | PASS |

## Honest scientific attribution

An earlier unguarded run suffered single-tensor runaway saturation at `model.layers.19.mlp.down_proj.weight` (`L019` zero-based): **-11.464 dB** wSQNR, independently reproduced as `-11.464177184859544 dB`, with **99.120343%** of q codes at `|q| >= 7`. The root cause of the run-to-run difference remains **unexplained** without reproducing the old commit; the retained artifact comparison is forensic evidence, not causal proof.

In this guarded `f55e547` run, the same tensor solved cleanly under `gptq_default`: **+21.511 dB** wSQNR, `loss_ratio=0.579925`, and **8.871875%** of q codes at `|q| >= 7`, with the stability guard active. The prior and current `layer_019` artifacts had 19 identical common tensors and 2 differing common tensors (`mlp.down_proj.q_pack` and `mlp.down_proj.u_pack`). This comparison establishes artifact facts only; it does not prove why the prior run saturated.

## Export, native serving, and parity

| Gate | Result |
|---|---|
| Export manifest | PASS: `hf_int4_g16_tensor_sha256/1`, 1,199 tensors, 11 non-weight files, 364 quantized modules, 0 bias-corr flags or tensor names |
| Public checkpoint verification | **PASS: 1,199/1,199 tensor payloads and 11/11 non-weight files SHA-256 verified bit-for-bit** |
| Pack/unpack verification | 364/364 pairs checked, round-trip exact, reference decoder agrees, 364 positive finite `d_row` tensors |
| Native server coverage | **364/364** quantized linear modules native Xe2, backend `native`, 0 bias-corr modules |
| Triton fallback count | **0**, including the wide `K=22016` down-projection coverage check |
| Server startup | 121 s |
| Tool parser smoke | PASS, `qwen3_coder`, one parsed `get_weather` call |
| WT2 served/offline W4A8 PPL | **34.42264 / 34.62249**, relative delta **0.5772%** |
| Code served/offline W4A8 PPL | **6.79728 / 6.77954**, relative delta **0.2617%** |
| PPL parity gate | PASS at tolerance 1% |

The intermediate per-layer export artifacts were cleaned after verification: 52 files, 16,337,158,928 bytes. That cleanup is evidence management only; it does not affect the exported checkpoint verification above.

## Deterministic `eval_diff_and_tools.py` quality battery

This battery completed at **20/26** and is explicitly **not a clean quality pass**. Schema `eval-diff-and-tools/2`, sampling mode `greedy`, seed `4242`; the server default was non-thinking for this deterministic battery.

| Category | Passed | Total | Pass rate |
|---|---:|---:|---:|
| code | 2 | 2 | 100.00% |
| exact | 2 | 5 | 40.00% |
| logprob | 4 | 4 | 100.00% |
| multiturn | 3 | 3 | 100.00% |
| tool | 9 | 12 | 75.00% |

Exact failure modes:

- `exact.arith.product128`: expected `121932631112635269`; response `123456789 * 987654321 = 1219373218`.
- `exact.arith.sumsq384`: expected `18948160`; response `23968032`.
- `exact.string.transform`: expected `k821_NDG-dirbyH`; response `k_128k-DGN-ybidiroH`.
- `tool.flights.numeric_exact`: parsed tool call matched exactly; post-tool synthesis missed required value `145`.
- `tool.loan.preserve_numbers`: parsed tool call matched exactly; post-tool synthesis used comma-formatted `$1,820.44`, so the exact required substring `1820.44` was absent.
- `tool.email.arrays_and_body`: the tool-call argument itself contained Cyrillic small letter `а` (`U+0430`) in `qa@example.com`, not a synthesis-only mismatch.

## Model-card sampling depth bench

Input pinning passed: prompts exact copy PASS and model-card sampling preset matched PASS (`temperature=0.6`, `top_p=0.95`, `enable_thinking=true`). The harness adds `preserve_thinking=false`; these are single-turn requests, so there is no prior assistant reasoning to preserve.

**All 9/9 rows hit the 512-token completion limit inside reasoning.** Final `content` was empty in every row; reasoning length ranged 1,992–2,410 characters. Decode tok/s therefore measures generated reasoning tokens, not completed final-answer text. The prebench loaded-server idle probe was 49.802 W at 74 C. The `COOL=60` target did not force every row to start at or below 60 C; measured row start/end ranges were **67–72 C / 68–73 C**.

| Depth | Reps | Prompt tokens | TTFT s | TTFT-derived prefill tok/s | Decode tok/s | Decode W | J/token | act MHz mean | End C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 92 | 0.101 | 908.8 | **27.63** | 230.2 | 8.332 | 2,552.65 | 69 |
| 8K | 3 | 8,002 | 4.351 | 1,839.19 | **26.35** | 229.7 | 8.718 | 2,531.5 | 70 |
| 32K | 3 | 32,578 | 27.854 | 1,169.61 | **23.19** | 229.7 | 9.908 | 2,445.93 | 73 |

TTFT-derived prefill is `usage.prompt_tokens / TTFT`; it is not isolated engine-native prefill. Decode uses the streamed observer `(completion_tokens - 1) / (last_stream_token_time - first_stream_token_time)`. The comparison divisor `28.87 tok/s` sometimes used for the older compressed-tensors W4A16 row is a useful speed reference, not a bit-identical workload shape: this run uses the HF-INT4-G16 GPTQ export, model-card sampling with thinking enabled, 512 maximum output tokens, max length 36,864, fp8 KV, one stream, and per-request energy/frequency observation.

## Files in this bundle

- `v2_gptq_kl_sanitized.json` — complete offline causal KL, bootstrap, layer-log, quantizer-shape, and stability-guard receipt.
- `nanbeige_v2_depth_cardsampling_sanitized.json` — complete raw depth-ladder cells, medians, energy/frequency rows, prompt hashes, and output/reasoning hashes.
- `eval_nanbeige_v2_sanitized.json` — complete deterministic quality-battery receipt with raw prompts, responses, parsed calls, and failure details.
- `manifest_and_ppl_parity_sanitized.json` — combined export manifest, public checkpoint verification, native server coverage, PPL parity, corpus/input verification, plugin commit, guard summary, and layer-19 artifact-forensics receipt.

## Source receipt digests

These SHA-256 values identify the unsanitized measurement receipts used to create this bundle. The unsanitized receipts remain private because they contain host-local paths and device identifiers.

| Source receipt | SHA-256 |
|---|---|
| `REPORT.md` | `98ac120364c9b4db27b8bca543bb4f5a21e6951052aa420545874d75031fc167` |
| `v2_gptq_kl.json` | `907fa9100dc9a2d137eaff3521e2544b94459632e132df9bbfef81d49d1f709b` |
| `nanbeige_v2_depth_cardsampling.json` | `84a55d92d1e870bce5e966422a8a784efd125b8751429160907b444d517f2a08` |
| `eval_nanbeige_v2.json` | `243105af3b705c964f9ff99e0a91d103d501d3754c74a0f68745cbf771764f3a` |
| `export_manifest_check.json` | `34c11087dd8fbd42df328adc5adf5cad20a4bdb48f4692f6764c4c9c4c9c98ef` |
| `served_ppl.json` | `3a682d9aa27cf81b547fcf0da40c4fb3049748c4d52e2c6d113982df92b720eb` |
| `server_log_gate.json` | `f09daaf32ea5debe3fdb5233004cf340a923e23c66688064fe1364d24769e5d0` |
| `guard_summary.json` | `1b27699b51f1674bd98ace99647d8bcc41bb65447df0e180ee5e2dcaef3cab38` |
| `quant_telemetry.json` | `a63e80525c174dd31dd51a7ed973e52077d8a1ff9b46e2e1cb50e05beca73928` |
| `plugin_git_state.json` | `63931b698446c27747512dfcbaf954e819f1f19bf6ee2fa2a50bc7cbe89c3273` |
| `corpus_verify.json` | `e5dace76a8864c91184c5121feeffe0fc6449df7a33d3989507f061be97ba8ee` |
| `depth_input_verify.json` | `4d2df894c677ffc63d8be561280f2ed7597cda25edd448b97d93b4198dafb005` |
| `layer19_prior_guarded_saturation.json` | `80fb3e55f2a9cb4a65ccdfdb27d17dc635e1083daec855c3b94b5b8559ae841b` |
| `layer20_down_proj_diagnostic.json` | `7f18a0d4f7027b0369318ceff8217222d4badd40396517586c940eda336aefe6` |
| `hf_int4_g16_conversion_report.json` | `89266494630e41a8c50798a35e0149f132bc2841719c45a7c67b9840fb18d856` |
| `server_startup.json` | `b1730cdafc7b1dae1642be70f1468c2d760313e06c66e1e10bd9d2ae8974d049` |
| `tool_parser_smoke.json` | `d3a6308bb573b107dba73ff8cc693d926f46cf8c33e349c754506102800e9eca` |
| `stage_layer_cleanup.json` | `432229847c9c333af15b520d619067b6b6f18ba5457134b03be5bfa7dda70443` |
| `verify_public_hf_checkpoint.log` | `ca754ce5bb0fad6fdf100249b9c5871765a8524c4bdd09579c9aeab16c23923c` |

The layer-19 forensics above draw on two per-tensor diagnostic receipts. `layer20_down_proj_diagnostic.json` (the file name counts layers from 1; the tensor is `model.layers.19.mlp.down_proj.weight`) holds the prior run's `gptq_sqnr_db = -11.464177184859544`. `layer19_prior_guarded_saturation.json` holds the `99.120343%` saturation share and this run's `guarded_current` diagnostics (`down_proj_absq_ge7_pct`, q-code histogram, packed/d_row hashes).

## Claim boundary

These are one-host measurements on one Intel Arc Pro B70. They establish this guarded export's measured quality gates, native serving parity, deterministic quality-battery outcome, and reasoning-token decode shape. They are not B60 results, not cross-hardware claims, not a clean task-quality pass, not final-answer throughput, and not evidence that the prior unguarded run's root cause is understood.
