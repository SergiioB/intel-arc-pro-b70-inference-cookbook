# Gemma-4-26B-A4B-it HF-INT4-G16, `vllm-hf-int4-g16-xpu@v0.5.0`: full measurement of the compressed KV cache (2026-12-03)

This generation measures what the [2026-12-02 candidate](../hf-int4-g16-v050-20261202/SUMMARY.md) left open: model-card sampled rates in an interleaved session, mean and tail KLD against BF16 KV, per-cell telemetry, a long-context question set, and two B70s. Same checkpoint, same image, plugin at the clean `v0.5.0` tag.

## Run shape

| Field | Value |
|---|---|
| Date | `2026-12-03` |
| Hardware | One B70 (card 2 of 2) at the `230 W` power cap for the one-card session; both B70s for the TP2 session. One request at a time. During the one-card session an unrelated, idle vLLM server was resident on the other card (§6 of the benchmark format asks for none) |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` (stock). TP2 adds the cookbook's `patches/patch_vllm_worker_affinity.py` and the [dual-B70 oneCCL environment](../../../docs/DUAL-B70-TP2.md) |
| Plugin | `vllm-hf-int4-g16-xpu` tag `v0.5.0` (`9200c4541c25e19c77c45438dfa418b60c94a623`), clean tree (every arm records an empty diff) |
| Model | [`SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) revision `f216daa33b3b58263e8f168c53cbbcaf9755dc31` |
| Precision | Weights INT4 (group 16, `hf_int4_g16/2`); activations: `HF_INT4_G16_MODE=auto` (W4A8 Digit-DPAS prefill, W4A16 decode); KV per arm: BF16 (`auto`), `turboquant_k8v4`, `turboquant_4bit_nc` |
| Serving flags | `HF_INT4_G16_BACKEND=native vllm serve --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --kv-cache-dtype <arm>`; own `VLLM_CACHE_ROOT` per arm. TP2: `--tensor-parallel-size 2 --enable-expert-parallel --gpu-memory-utilization 0.85` |
| Attention backend | BF16 KV runs vLLM's `TRITON_ATTN`; TurboQuant arms run the plugin's `Xe2TurboQuantAttentionBackend`. Every BF16-vs-TurboQuant difference below covers KV format and backend together |
| Harness | [`b70-hf-int4-g16-live-arms.py`](../../../benchmarks/b70-hf-int4-g16-live-arms.py) steps `kld`, `ladder_sampled`, `longqa` (one card) and `ppl`, `ladder` (TP2); [`b70-paired-kld.py`](../../../benchmarks/b70-paired-kld.py), [`b70-paired-served-ppl.py`](../../../benchmarks/b70-paired-served-ppl.py), [`b70-telemetry-summary.py`](../../../benchmarks/b70-telemetry-summary.py). The input rows are the previous generation's [`ppl_rows.json`](../hf-int4-g16-v050-20261202/ppl_rows.json); `prompt_sha256.json` pins the prompt at each depth |
| Harness versions (SHA-256 of the file, first 12, and commit) | TP2 session: the `b70-hf-int4-g16-live-arms.py` of cookbook `9c77336`; one-card session `df12cfb4c10a` (`5eefa5b`); long-QA session `114c315dbb0b` (`c2e2d44`, chat template, thinking off, 128 tokens). Each later commit changes only steps that the earlier sessions did not publish |

Arm names: `b1`, `b2`, `b3` are BF16 KV boots; `c1` is `k8v4`, `c2` is `4bit_nc`. The one-card session ran `b1 -> c1 -> b2 -> c2 -> b3`.

## 1. Model-card sampled decode, interleaved, one B70

Sampling from `generation_config.json`: temperature 1.0, top_p 0.95, top_k 64; seeds 1000-1002; 256 output tokens with `ignore_eos`; non-repetitive prompts (corpus text, not filler); n=3, median. `ladder_sampled` in `arms_card1.json`.

| Arm | KV | KV tokens | Decode tok/s at 0 / 8K / 32K | TTFT at 8K / 32K | Prefill tok/s at 32K |
|---|---|---:|---:|---:|---:|
| `b1` | BF16 | 208,498 | 87.83 / 56.10 / 39.08 | 12.44 / 181.80 s | 178.0 |
| **`c1`** | **`k8v4`** | **198,486** | **78.54 / 75.08 / 64.81** | **4.43 / 45.25 s** | **715.3** |
| `b2` | BF16 | 208,498 | 88.07 / 56.16 / 39.13 | 12.45 / 182.60 s | 177.3 |
| `c2` | `4bit_nc` | 198,171 | 80.78 / 66.71 / 55.86 | 4.48 / 45.36 s | 713.5 |
| `b3` | BF16 | 208,498 | 88.14 / 56.07 / 39.13 | 12.44 / 182.04 s | 177.8 |

The 32K prompt is 32,368 tokens. The three BF16 boots agree within 0.06 tok/s at 8K and 32K, so drift during the session is below the arm differences. At 32K, `k8v4` decodes 1.66× BF16 (64.81 against 39.08 to 39.13) and `4bit_nc` 1.43×. At depth 0, `k8v4` is 11% slower (78.54 against 87.83 to 88.14). Single runs at depth 0 spread from 77.0 to 88.8 tok/s inside every arm, so read depth 0 as ±5%. The prefill gain (TTFT 182 s to 45 s at 32K) is the plugin backend's chunked prefill against `TRITON_ATTN`, not the KV format.

## 2. Top-k KLD against BF16 KV (`kld_vs_b1.{txt,json}`, `kld_per_position_*.json.gz`)

The 8 `long4k` rows of 4,096 tokens, scored from position 512: 28,672 positions; positions ≥ 2,048 (16,384) read K/V back from the cache. The server returns the top 100 logprobs per position. `b70-paired-kld.py` reports a lower bound on KL(BF16 ‖ arm): one cell per token in both top-100 lists or equal to the actual next token, plus one residual cell. The top 100 cover 99.2% of the BF16 mass on average. 95% CI: 32-position block bootstrap, 2,000 resamples.

| Arm against `b1` | Positions | Mean KL ≥ (nats) | 95% CI | p99 | p99.9 | Max | Top-1 agreement |
|---|---|---:|---|---:|---:|---:|---:|
| `b2` (BF16, new boot) | all | 0 | | 0 | 0 | 0 | 100% |
| `c1` `k8v4` | cached | 0.0236 | [0.0181, 0.0298] | 0.247 | 4.07 | 16.42 | 96.59% |
| `c1` `k8v4` | uncached | 0.0143 | [0.0112, 0.0179] | 0.207 | 2.07 | 5.99 | 97.44% |
| `c2` `4bit_nc` | cached | 0.0210 | [0.0167, 0.0259] | 0.298 | 2.40 | 12.60 | 96.48% |
| `c2` `4bit_nc` | uncached | 0.0143 | [0.0112, 0.0179] | 0.207 | 2.07 | 5.99 | 97.44% |

Three facts locate the drift:

1. BF16 KV repeats exactly across boots on Gemma (`b2` = `b1` at every position, top-100 file SHA-256 equal).
2. The uncached positions give the same KL for `k8v4` and `4bit_nc` to six digits. Those positions never read the cache, so 0.0143 nats is the attention backend (`TRITON_ATTN` against the plugin's TurboQuant prefill), not the KV format.
3. The tail sits at chat-segment starts. The corpus joins 512-token chat-calibration rows; 70 of the 83 `k8v4` positions with KL above 1 nat fall within 16 tokens after a 512-token row start, where both arms are confident about different control tokens. Excluding those 16 positions per row: cached mean 0.0116 (`k8v4`) and 0.0127 (`4bit_nc`) against 0.0076 uncached, so the part attributable to reading compressed K/V back is about 0.004 to 0.005 nats per token.

## 3. Long-context questions, 16K (`arms_longqa.json`)

One table of 589 records (`Record ABC-123: assigned value 12345; linked record XYZ-678.`, seeded, no repeated lines) sized to 15,770 tokens, then one question; 12 questions: 6 direct lookups at fixed depths, 3 two-hop (value of the linked record), 3 reverse (which record has this value). Chat template with thinking off, greedy, 128 output tokens, pass = expected string in the answer. A separate session of fresh boots (`*_lq_*`), same image, tag and flags as §1. The first attempt sent raw completions with a 16-token budget; reasoning models spent it thinking, so it is superseded (kept as `longqa_raw_completion_superseded` in `arms_card1.json`).

| Arm | Passed | Changed items against BF16 KV |
|---|---:|---|
| BF16 KV | 11/12 | reference; fails `twohop-0` (expected 60883, answers 57498) |
| `k8v4` | 11/12 | none broken or fixed; `twohop-0` fails with a different wrong answer (57495) |
| `4bit_nc` | 11/12 | none; every answer identical to BF16 |

The three KV formats pass and fail the same questions; `k8v4` and `4bit_nc` give the BF16 answer string on 23 of 24 questions.

## 4. Two B70s, TP2 with expert parallelism (`arms_tp2.json`, `paired_ppl_tp2.{txt,json}`)

`--tensor-parallel-size 2 --enable-expert-parallel`, `--gpu-memory-utilization 0.85`, 32K maximum. The ladder is the greedy filler-prompt ladder of the previous generation (`exactness-only`, repetitive text, not a public speed); one boot per arm.

| Arm | KV | KV tokens | Decode tok/s at 0 / 8K / 32K | TTFT at 8K / 32K | Prefill tok/s at 32K |
|---|---|---:|---:|---:|---:|
| `X_G_tp2ep_bf16kv` | BF16 | 635,978 | 103.52 / 66.45 / 41.82 | 6.69 / 89.25 s | 361.4 |
| `X_G_tp2ep_k8v4` | `k8v4` | 602,763 | 99.14 / 86.38 / 73.84 | 3.03 / 25.08 s | 1,286.4 |

Against the one-card greedy ladder of the previous generation (BF16 `G1` 92.19 / 58.57 / 40.58, `k8v4` `G3` 90.04 / 78.93 / 68.69): TP2 adds 3% to 14% decode for one request and cuts TTFT by 30% to 51%. BF16 KV prefill at 32K is 2.03× one card (361.4 against 177.7 tok/s).

Served PPL, `k8v4` against BF16 KV inside TP2 (CI as exp(ΔNLL) − 1):

| Domain | BF16 | `k8v4` | Change [95% CI] |
|---|---:|---:|---|
| WT2 | 24.67947 | 24.70582 | +0.11% [−0.65%, +0.84%] |
| Code | 12.08006 | 12.21149 | +1.09% [−0.31%, +2.45%] |
| `long4k` cached | 12.26856 | 12.34553 | **+0.63% [−0.05%, +1.33%]** |

The upper bound at cached positions (+1.33%) is above the campaign's 1% KV gate, which the one-card `k8v4` passed (−0.33% [−1.10%, +0.44%]). The WT2 and Code rows never read the cache and also move (Code +1.09%), so part of the shift is the backend under TP2, as in §2. One boot per arm; a repeat pair was not run.

## 5. Telemetry (`telemetry_card1.{txt,json}`, `telemetry/`)

Sampled once a second from sysfs: energy counter (mean power is its slope), `gt0` actual frequency, package and VRAM temperature. Power cap read at start: 230 W on every arm.

| Arm | Step | Mean power | Busy fraction | Busy clock | Peak package / VRAM |
|---|---|---:|---:|---:|---|
| `b1` BF16 | `ladder_sampled` (636 s) | 175.3 W | 99% | 2,779 MHz | 74 / 86 °C |
| `c1` `k8v4` | `ladder_sampled` (189 s) | 178.9 W | 96% | 2,717 MHz | 76 / 84 °C |
| `c2` `4bit_nc` | `ladder_sampled` (193 s) | 178.0 W | 96% | 2,715 MHz | 76 / 84 °C |
| `b3` BF16 | `ladder_sampled` (637 s) | 175.1 W | 98% | 2,781 MHz | 75 / 86 °C |

Gemma stays below the 230 W cap and near the 2.8 GHz clock ceiling in every arm, so the arm differences are not power or thermal throttling. The TP2 session ran before the telemetry change and has no telemetry.

## 6. Findings

1. `k8v4` is the faster KV at depth on one B70 with model-card sampling: 64.81 against 39.1 tok/s at 32K, TTFT 45 s against 182 s.
2. Mean KLD against BF16 KV is 0.024 nats at cached positions; 0.014 of it is already present where no cache is read (backend), and the tail is at chat-segment starts.
3. Under TP2+EP, `k8v4` misses the 1% PPL gate on the CI upper bound (+1.33%, one boot per arm). The one-card result stands; the TP2 route needs repeat boots before a KV recommendation.
4. TP2 helps prefill (2.03× at 32K with BF16 KV) more than single-request decode (+3% to +14%).

## Not tested

Repeat boots for TP2 arms; TP2 telemetry and sampled rates; TP2 `4bit_nc`; contexts above 32K in this generation; concurrency above 1; B60.

## Files

| File | Holds |
|---|---|
| `arms_card1.json`, `arms_longqa.json`, `arms_tp2.json` | Every arm record (model path replaced by the Hugging Face id) |
| `kld_vs_b1.{txt,json}` | §2 statistics |
| `kld_per_position_<arm>.json.gz` | Per position: KL lower bound, top-1 agreement, both actual-token logprobs; SHA-256 of the raw top-100 files |
| `paired_ppl_tp2.{txt,json}` | §4 paired PPL |
| `telemetry_card1.{txt,json}`, `telemetry_longqa.{txt,json}`, `telemetry/*.csv` | §5 summaries and raw 1 Hz samples |
| `prompt_sha256.json` | SHA-256 of the natural prompt token ids per depth |
