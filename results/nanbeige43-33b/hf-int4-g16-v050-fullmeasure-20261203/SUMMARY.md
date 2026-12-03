# Nanbeige4.3-33B HF-INT4-G16, `vllm-hf-int4-g16-xpu@v0.5.0`: full measurement of the compressed KV cache (2026-12-03)

This generation measures what the [2026-12-02 candidate](../hf-int4-g16-v050-20261202/SUMMARY.md) left open: model-card sampled rates in an interleaved session, mean and tail KLD against BF16 KV with a BF16 repeat boot, per-cell telemetry, a long-context question set, two B70s, and an end-to-end check of the TurboQuant mixed-prefill bug on stock vLLM. Same checkpoint, same image, plugin at the clean `v0.5.0` tag.

## Run shape

| Field | Value |
|---|---|
| Date | `2026-12-03` |
| Hardware | One B70 (card 2 of 2) at the `230 W` power cap for the one-card sessions; both B70s for the TP2 session. One request at a time. During the one-card sessions an unrelated, idle vLLM server was resident on the other card (§6 of the benchmark format asks for none) |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` (stock). TP2 adds the cookbook's `patches/patch_vllm_worker_affinity.py` and the [dual-B70 oneCCL environment](../../../docs/DUAL-B70-TP2.md) |
| Plugin | `vllm-hf-int4-g16-xpu` tag `v0.5.0` (`9200c4541c25e19c77c45438dfa418b60c94a623`), clean tree (every arm records an empty diff) |
| Model | [`SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ) revision `51a0a8570b82715f057f47e700ceb03e1fbb781a` |
| Precision | Weights INT4 (group 16); activations: `HF_INT4_G16_MODE=auto` (W4A8 Digit-DPAS prefill, W4A16 decode); KV per arm: BF16 (`auto`), `turboquant_k8v4`, `turboquant_4bit_nc` |
| Serving flags | `HF_INT4_G16_BACKEND=native vllm serve --max-model-len 16384 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --trust-remote-code --kv-cache-dtype <arm>` on one card (BF16 KV does not fit 32K on one card, so every one-card arm uses 16K); own `VLLM_CACHE_ROOT` per arm. TP2: `--max-model-len 32768 --tensor-parallel-size 2 --gpu-memory-utilization 0.85` |
| Attention backend | BF16 KV runs vLLM's `TRITON_ATTN`; TurboQuant arms run the plugin's `Xe2TurboQuantAttentionBackend` unless an arm sets `HF_INT4_G16_XE2_TQ_ATTN=0` |
| Harness | [`b70-hf-int4-g16-live-arms.py`](../../../benchmarks/b70-hf-int4-g16-live-arms.py) steps `kld`, `ladder_sampled`, `longqa` (one card) and `ppl`, `ladder` (TP2); [`b70-paired-kld.py`](../../../benchmarks/b70-paired-kld.py), [`b70-paired-served-ppl.py`](../../../benchmarks/b70-paired-served-ppl.py), [`b70-telemetry-summary.py`](../../../benchmarks/b70-telemetry-summary.py), [`b70-tq-mixed-prefill-repro.py`](../../../benchmarks/b70-tq-mixed-prefill-repro.py). The input rows are the previous generation's [`ppl_rows.json`](../hf-int4-g16-v050-20261202/ppl_rows.json); `prompt_sha256.json` pins the prompt at each depth |
| Harness versions (SHA-256 of the file, first 12, and commit) | TP2 session: the `b70-hf-int4-g16-live-arms.py` of cookbook `9c77336`; one-card session `df12cfb4c10a` (`5eefa5b`); long-QA session `114c315dbb0b` (`c2e2d44`, chat template, thinking off, 128 tokens); Nanbeige sampled session `c5f6e1b73ae5` (`311f744`, adds `--sampling` and refuses to run without card sampling values). Each later commit changes only steps that the earlier sessions did not publish |

Arm names: `b1`, `b2`, `b3` are BF16 KV boots; `c1` is `k8v4`, `c2` is `4bit_nc`. Each one-card session ran `b1 -> c1 -> b2 -> c2 -> b3`.

## 1. Model-card sampled decode, interleaved, one B70 (`arms_sampled_cardpreset.json`)

Nanbeige's `generation_config.json` carries no sampling values, so the harness sets the model card's (temperature 0.6, top_p 0.95) with `--sampling`; seeds 1000-1002; 256 output tokens with `ignore_eos`; non-repetitive prompts (corpus text); raw completions; n=3, median; 16K maximum. A separate session of fresh boots (`N_s_*`). The first attempt in the one-card session ran at vLLM's defaults (temperature 1.0, no top_p) and is superseded (`ladder_sampled_vllm_defaults_superseded` in `arms_card1.json`).

| Arm | KV | KV tokens | Decode tok/s at 0 / 8K / 16K | TTFT at 8K / 16K | Prefill tok/s at 16K |
|---|---|---:|---:|---:|---:|
| `b1` | BF16 | 22,784 | 28.13 / 25.69 / 23.89 | 4.10 / 9.15 s | 1,748 |
| **`c1`** | **`k8v4`** | **52,704** | **26.69 / 23.67 / 21.48** | **4.41 / 10.05 s** | **1,590** |
| `b2` | BF16 | 22,784 | 28.09 / 25.63 / 23.85 | 4.10 / 9.15 s | 1,748 |
| `c2` | `4bit_nc` | 70,624 | 25.84 / 21.06 / 18.08 | 4.45 / 10.17 s | 1,572 |
| `b3` | BF16 | 22,784 | 28.08 / 25.64 / 23.85 | 4.10 / 9.15 s | 1,747 |

The 16K prompt is 15,984 tokens. The three BF16 boots agree within 0.06 tok/s, and runs inside an arm within 0.05 tok/s. At 16K, `k8v4` costs 10% decode (21.48 against 23.85 to 23.89) for 2.31× the KV tokens; `4bit_nc` costs 24% for 3.10×. TTFT rises by 10% to 11%.

## 2. Top-k KLD against BF16 KV (`kld_vs_b1.{txt,json}`, `kld_per_position_*.json.gz`)

The 8 `long4k` rows of 4,096 tokens, scored from position 512: 28,672 positions; positions ≥ 2,048 (16,384) read K/V back from the cache. Top 100 logprobs per position; `b70-paired-kld.py` reports a lower bound on KL(BF16 ‖ arm) (shared top-100 tokens plus the actual token, one residual cell). The top 100 cover 97.7% of the BF16 mass on average. 95% CI: 32-position block bootstrap, 2,000 resamples.

| Arm against `b1` | Positions | Mean KL ≥ (nats) | 95% CI | p99 | p99.9 | Max | Top-1 agreement |
|---|---|---:|---|---:|---:|---:|---:|
| `b2` (BF16, new boot) | all | 0 | | 0 | 0 | 0 | 100% |
| `c1` `k8v4` | cached | 0.0126 | [0.0107, 0.0148] | 0.109 | 1.42 | 5.85 | 96.47% |
| `c2` `4bit_nc` | cached | 0.0147 | [0.0128, 0.0168] | 0.146 | 1.71 | 6.75 | 96.10% |
| `c1`, `c2` | uncached | 0 | | 0 | 0 | 0 | 100% |

This is the cleanest KV measurement of the three models. BF16 KV repeats exactly across boots, and both TurboQuant arms equal BF16 at every position that does not read the cache, so the backend adds nothing there. The whole drift is the compressed cache: 0.0126 nats per cached token for `k8v4` and 0.0147 for `4bit_nc`, with the top token changing at 3.5% and 3.9% of cached positions. No large-KL position falls at a row start (0 of 22 and 0 of 32 above 1 nat). The served PPL change from the same requests is small: long4k PPL `b1` 9.56083, `c1` 9.56507 (+0.04%), `c2` 9.58829 (+0.29%).

## 3. Long-context questions, 16K (`arms_longqa.json`)

One table of 586 records (`Record ABC-123: assigned value 12345; linked record XYZ-678.`, seeded, no repeated lines) sized to 15,710 tokens, then one question; 12 questions: 6 direct lookups at fixed depths, 3 two-hop (value of the linked record), 3 reverse (which record has this value). Chat template with thinking off, greedy, 128 output tokens, pass = expected string in the answer. A separate session of fresh boots (`*_lq_*`), same image, tag and flags as §1. The first attempt sent raw completions with a 16-token budget; reasoning models spent it thinking, so it is superseded (kept as `longqa_raw_completion_superseded` in `arms_card1.json`).

| Arm | Passed | Changed items against BF16 KV |
|---|---:|---|
| BF16 KV | 11/12 | reference; fails `twohop-2` (expected 47928, answers 79136) |
| `k8v4` | 11/12 | none; every answer identical to BF16 |
| `4bit_nc` | 11/12 | none broken or fixed; `twohop-1` passes with a differently worded answer |

The three KV formats pass and fail the same questions.

## 4. Two B70s, TP2 (`arms_tp2.json`, `paired_ppl_tp2.{txt,json}`)

`--tensor-parallel-size 2`, `--gpu-memory-utilization 0.85`, 32K maximum. Greedy filler-prompt ladder as in the previous generation (`exactness-only`, repetitive text, not a public speed); one boot per arm.

| Arm | KV | KV tokens | Decode tok/s at 0 / 8K / 32K | TTFT at 8K / 32K | Prefill tok/s at 32K |
|---|---|---:|---:|---:|---:|
| `X_N_tp2_bf16kv` | BF16 | 141,440 | 50.55 / 45.79 / 37.89 | 3.97 / 19.11 s | 1,686 |
| `X_N_tp2_k8v4` | `k8v4` | 328,864 | 46.23 / 38.85 / 25.69 | 4.22 / 21.17 s | 1,522 |

On two cards BF16 KV fits a 32K maximum, which one card does not (22,784 KV tokens at a 16K maximum). Against one card (greedy, previous generation: BF16 `N0` 28.42 / 25.95 at 0 / 8K, `k8v4` `N2` 26.99 / 23.96 / 18.25), TP2 decodes 1.41× to 1.78× faster for one request. At 32K, `k8v4` decodes 32% slower than BF16 under TP2 (25.69 against 37.89). Served PPL, `k8v4` against BF16 KV inside TP2: WT2 −0.32% [−0.81%, +0.16%], Code +0.38% [−0.09%, +0.84%], `long4k` cached **+0.13% [−0.19%, +0.47%]**, inside the 1% gate.

## 5. Stock vLLM reaches the TurboQuant mixed-prefill bug on XPU (`repro/`, `repro/run2/`)

The bug: TurboQuant prefill takes a batched no-cache path when the batch-wide `max_query_len == max_seq_len`. A chunked continuation that shares a step with a fresh prompt at least as long as the continuation's whole sequence then attends only to its own new tokens. Upstream fix: [vllm-project/vllm#67789](https://github.com/vllm-project/vllm/pull/67789). The plugin fixed its own backend in `957786f` (part of `v0.5.0`).

`b70-tq-mixed-prefill-repro.py` builds the step on purpose, offline (`LLM.generate`, FCFS, 2,048-token budget, prefix cache off, `--max-model-len 4096`). F (1,800 tokens, 1 output token) is submitted first, then A, then B. With FCFS and a 2,048-token budget, F and the first 248 tokens of A fill step 1, and A's last 352 tokens (sequence 600) share step 2 with B. This placement follows from the budget arithmetic; the script does not log the scheduler's step composition. In "mixed", B has 1,000 tokens (≥ 600, so the path is taken); in "control", B has 500 tokens. A holds a 4-digit passcode in its first 248 tokens and asks for it at the end. 8 passcodes; greedy, 12 output tokens. A's prompt logprobs at positions 248 to 599 are compared with A run alone in the same boot.

Two runs, each a fresh boot per arm: run 1 (`repro/`, script of `5eefa5b`) and run 2 (`repro/run2/`, the published script of `9d00ed6`, which only moves the vLLM imports into the container). Each cell is run 1 / run 2.

| Arm | A alone | Mixed: passcode found | Mixed: mean / max \|Δ logprob\| vs alone | Control: found | Control: mean / max \|Δ\| |
|---|---:|---:|---|---:|---|
| BF16 KV (`TRITON_ATTN`) | 8/8, 8/8 | 8/8, 8/8 | 0 / 0, both runs | 8/8, 8/8 | 0 / 0, both runs |
| **Stock vLLM TurboQuant `k8v4`** (`HF_INT4_G16_XE2_TQ_ATTN=0`) | 8/8, 8/8 | **4/8, 2/8** | **4.29 / 37.27, 6.75 / 37.27** | 8/8, 8/8 | 0.053 / 5.41, 0.034 / 3.47 |
| Plugin TurboQuant `k8v4` (`v0.5.0`) | 8/8, 8/8 | 8/8, 8/8 | 0.071 / 4.37, 0.046 / 4.27 | 8/8, 8/8 | 0.068 / 4.40, 0.070 / 4.40 |

Stock vLLM 0.31 on XPU loses 4 of 8 passcodes in run 1 and 6 of 8 in run 2, and the continuation's logprobs move by 4.29 and 6.75 nats on average. The plugin finds 8 of 8 in both runs. BF16 KV repeats exactly across the two runs; both TurboQuant arms do not (passcodes 2 and 3 flip for stock, the plugin's residuals move), so the TurboQuant result varies from boot to boot, and the stock miss count is a range, not a constant. The plugin's mixed residual (0.071 and 0.046 nats) is of the same size as its control residual (0.068 and 0.070): the chunked read of the compressed cache against A's unchunked run, with or without the fresh prompt.

## 6. Telemetry (`telemetry_*.{txt,json}`, `telemetry/`)

| Arm | Step | Mean power | Busy fraction | Busy clock | Peak package / VRAM |
|---|---|---:|---:|---:|---|
| `b1` BF16 | `ladder_sampled` (133 s) | 223.8 W | 98% | 2,438 MHz | 78 / 82 °C |
| `c1` `k8v4` | `ladder_sampled` (145 s) | 223.9 W | 98% | 2,516 MHz | 78 / 82 °C |
| `b2` BF16 | `ladder_sampled` (133 s) | 224.5 W | 98% | 2,421 MHz | 78 / 82 °C |
| `c2` `4bit_nc` | `ladder_sampled` (156 s) | 225.1 W | 99% | 2,590 MHz | 78 / 80 °C |
| `b3` BF16 | `ladder_sampled` (134 s) | 223.6 W | 97% | 2,458 MHz | 78 / 82 °C |
| BF16 KV (`N_lq_bf16kv`) | `longqa` (117 s) | 230.0 W | 100% | 2,298 MHz | 77 / 80 °C |

Nanbeige runs near the 230 W cap (224 W over the ladder, at the cap during the 16K prefills of `longqa`, where the clock drops to about 2.3 GHz). The arms share that limit. The TP2 session has no telemetry.

## 7. Findings

1. With model-card sampling at 16K on one B70, `k8v4` costs 10% decode for 2.31× the KV tokens; `4bit_nc` costs 24% for 3.10×.
2. Nanbeige gives the cleanest KLD: 0 between BF16 boots and 0 at uncached positions, so 0.0126 nats (`k8v4`) and 0.0147 (`4bit_nc`) per cached token is the compressed cache alone.
3. Stock vLLM TurboQuant on XPU drops 4 and 6 of 8 passcodes in a mixed prefill step over two runs; the plugin `v0.5.0` keeps 8 of 8 in both.
4. TP2 gives BF16 KV a 32K context and 1.41× to 1.78× single-request decode; `k8v4` stays inside the PPL gate under TP2.

## Not tested

Repeat boots for TP2 arms; TP2 telemetry and sampled rates; TP2 `4bit_nc`; one-card contexts above 16K in this generation; concurrency above 1; the mixed-prefill repro on other models or with prefix caching on; B60.

## Files

| File | Holds |
|---|---|
| `arms_card1.json`, `arms_sampled_cardpreset.json`, `arms_longqa.json`, `arms_tp2.json` | Every arm record (model path replaced by the Hugging Face id). In `arms_card1.json`, `ladder_sampled_vllm_defaults_superseded` and `longqa_raw_completion_superseded` are the first attempts, kept for the record |
| `kld_vs_b1.{txt,json}` | §2 statistics |
| `kld_per_position_<arm>.json.gz` | Per position: KL lower bound, top-1 agreement, both actual-token logprobs; SHA-256 of the raw top-100 files |
| `paired_ppl_tp2.{txt,json}` | §4 paired PPL |
| `repro/*.json`, `repro/run2/*.json` | §5 per-trial outputs, prompt logprobs and summary, runs 1 and 2 |
| `telemetry_*.{txt,json}`, `telemetry/*.csv` | §6 summaries and raw 1 Hz samples |
| `prompt_sha256.json` | SHA-256 of the natural prompt token ids per depth |
