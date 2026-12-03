# Qwen3.8-27B HF-INT4-G16, `vllm-hf-int4-g16-xpu@v0.5.0`: full measurement of the compressed KV cache (2026-12-03)

This generation measures what the [2026-12-02 candidate](../hf-int4-g16-v050-20261202/SUMMARY.md) left open: model-card sampled rates in an interleaved session, mean and tail KLD against BF16 KV with a BF16 repeat boot as the noise floor, per-cell telemetry, a long-context question set, and two B70s. Same checkpoint, same image, plugin at the clean `v0.5.0` tag.

## Run shape

| Field | Value |
|---|---|
| Date | `2026-12-03` |
| Hardware | One B70 (card 2 of 2) at the `230 W` power cap for the one-card session; both B70s for the TP2 session. One request at a time. During the one-card session an unrelated, idle vLLM server was resident on the other card (§6 of the benchmark format asks for none) |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` (stock). TP2 adds the cookbook's `patches/patch_vllm_worker_affinity.py` and the [dual-B70 oneCCL environment](../../../docs/DUAL-B70-TP2.md) |
| Plugin | `vllm-hf-int4-g16-xpu` tag `v0.5.0` (`9200c4541c25e19c77c45438dfa418b60c94a623`), clean tree (every arm records an empty diff) |
| Model | [`SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ), the checkpoint of the previous generation. Hybrid: 16 of 64 layers are full attention and hold KV; the rest are linear attention |
| Precision | Weights INT4 (group 16); activations: `HF_INT4_G16_MODE=auto` (W4A8 Digit-DPAS prefill, W4A16 decode); KV per arm: BF16 (`auto`), `turboquant_k8v4`, `turboquant_4bit_nc` |
| Serving flags | `HF_INT4_G16_BACKEND=native vllm serve --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --trust-remote-code --kv-cache-dtype <arm>`; own `VLLM_CACHE_ROOT` per arm. TP2: `--tensor-parallel-size 2 --gpu-memory-utilization 0.85` |
| Attention backend | BF16 KV runs vLLM's `TRITON_ATTN`; TurboQuant arms run the plugin's `Xe2TurboQuantAttentionBackend` |
| Harness | [`b70-hf-int4-g16-live-arms.py`](../../../benchmarks/b70-hf-int4-g16-live-arms.py) steps `kld`, `ladder_sampled`, `longqa` (one card) and `ppl`, `ladder` (TP2); [`b70-paired-kld.py`](../../../benchmarks/b70-paired-kld.py), [`b70-paired-served-ppl.py`](../../../benchmarks/b70-paired-served-ppl.py), [`b70-telemetry-summary.py`](../../../benchmarks/b70-telemetry-summary.py). The input rows are the previous generation's [`ppl_rows.json`](../hf-int4-g16-v050-20261202/ppl_rows.json); `prompt_sha256.json` pins the prompt at each depth |
| Harness versions (SHA-256 of the file, first 12, and commit) | TP2 session: the `b70-hf-int4-g16-live-arms.py` of cookbook `9c77336`; one-card session `df12cfb4c10a` (`5eefa5b`); long-QA session `114c315dbb0b` (`c2e2d44`, chat template, thinking off, 128 tokens). Each later commit changes only steps that the earlier sessions did not publish |

Arm names: `b1`, `b2`, `b3` are BF16 KV boots; `c1` is `k8v4`, `c2` is `4bit_nc`. The one-card session ran `b1 -> c1 -> b2 -> c2 -> b3`.

## 1. Model-card sampled decode, interleaved, one B70

Sampling from `generation_config.json` (the model card's thinking preset): temperature 1.0, top_p 0.95, top_k 20; seeds 1000-1002; 256 output tokens with `ignore_eos`; non-repetitive prompts (corpus text); raw completions (no chat template); n=3, median. `ladder_sampled` in `arms_card1.json`.

| Arm | KV | KV tokens | Decode tok/s at 0 / 8K / 32K | TTFT at 8K / 32K | Prefill tok/s at 32K |
|---|---|---:|---:|---:|---:|
| `b1` | BF16 | 96,779 | 31.43 / 30.14 / 27.78 | 3.40 / 15.65 s | 2,068 |
| **`c1`** | **`k8v4`** | **227,651** | **30.68 / 29.14 / 25.70** | **3.49 / 16.88 s** | **1,917** |
| `b2` | BF16 | 96,779 | 31.45 / 30.17 / 27.79 | 3.40 / 15.66 s | 2,068 |
| `c2` | `4bit_nc` | 313,636 | 30.34 / 27.29 / 21.15 | 3.50 / 17.04 s | 1,900 |
| `b3` | BF16 | 96,779 | 31.50 / 30.20 / 27.83 | 3.40 / 15.66 s | 2,067 |

The 32K prompt is 32,368 tokens. The three BF16 boots agree within 0.07 tok/s, and runs inside an arm within 0.07 tok/s. At 32K, `k8v4` costs 7.5% to 7.7% decode (25.70 against 27.78 to 27.83) for 2.35× the KV tokens; `4bit_nc` costs 24% for 3.24×. These match the greedy rates of the previous generation within 2% (`Q2` 26.01, `Q4` 21.37 at 32K).

## 2. Top-k KLD against BF16 KV (`kld_vs_b1.{txt,json}`, `kld_per_position_*.json.gz`)

The 8 `long4k` rows of 4,096 tokens, scored from position 512: 28,672 positions; positions ≥ 2,048 (16,384) read K/V back from the cache. Top 100 logprobs per position; `b70-paired-kld.py` reports a lower bound on KL(BF16 ‖ arm) (shared top-100 tokens plus the actual token, one residual cell). The top 100 cover 97.7% of the BF16 mass on average. 95% CI: 32-position block bootstrap, 2,000 resamples.

| Arm against `b1` | Positions | Mean KL ≥ (nats) | 95% CI | p99 | p99.9 | Max | Top-1 agreement |
|---|---|---:|---|---:|---:|---:|---:|
| **`b2` (BF16, new boot: noise floor)** | cached | 0.00326 | [0.00289, 0.00369] | 0.042 | 0.186 | 1.04 | 98.09% |
| `b2` | uncached | 0.00430 | [0.00379, 0.00485] | 0.069 | 0.193 | 0.96 | 98.10% |
| `c1` `k8v4` | cached | 0.00354 | [0.00313, 0.00402] | 0.046 | 0.221 | 0.82 | 97.77% |
| `c1` `k8v4` | uncached | 0.00412 | [0.00361, 0.00467] | 0.066 | 0.225 | 0.76 | 98.14% |
| `c2` `4bit_nc` | cached | 0.00364 | [0.00332, 0.00400] | 0.048 | 0.175 | 0.54 | 97.92% |
| `c2` `4bit_nc` | uncached | 0.00443 | [0.00390, 0.00502] | 0.074 | 0.220 | 0.64 | 97.92% |

Two BF16 boots of the same server differ by 0.0033 nats per cached token and agree on the top token at 98.1% of positions. `k8v4` and `4bit_nc` land inside that spread: their CIs overlap the BF16-repeat CI at cached and uncached positions. On this model, KLD cannot separate either compressed KV from boot-to-boot variation. The BF16 repeat also shows that the per-boot variation of `DNR-053` is not specific to TurboQuant (`DNR-054`). Long4k PPL from the same requests: `b1` 3.94938, `b2` 3.95133, `c1` 3.95055, `c2` 3.95328.

## 3. Long-context questions, 16K (`arms_longqa.json`)

One table of 586 records (`Record ABC-123: assigned value 12345; linked record XYZ-678.`, seeded, no repeated lines) sized to 15,793 tokens, then one question; 12 questions: 6 direct lookups at fixed depths, 3 two-hop (value of the linked record), 3 reverse (which record has this value). Chat template with thinking off, greedy, 128 output tokens, pass = expected string in the answer. A separate session of fresh boots (`*_lq_*`), same image, tag and flags as §1. The first attempt sent raw completions with a 16-token budget; reasoning models spent it thinking, so it is superseded (kept as `longqa_raw_completion_superseded` in `arms_card1.json`).

| Arm | Passed | Changed items against BF16 KV |
|---|---:|---|
| BF16 KV | 10/12 | reference; fails `direct-5` (expected 24053, answers 17492) and `twohop-2` (expected 47928, answers 75755) |
| `k8v4` | 10/12 | none broken or fixed; `twohop-2` fails with a different wrong answer (17331) |
| `4bit_nc` | 10/12 | none broken or fixed; `twohop-2` answers 17331, as `k8v4` |

The three KV formats pass and fail the same questions.

## 4. Two B70s, TP2 (`arms_tp2.json`, `paired_ppl_tp2.{txt,json}`)

`--tensor-parallel-size 2`, `--gpu-memory-utilization 0.85`, 32K maximum. Greedy filler-prompt ladder as in the previous generation (`exactness-only`, repetitive text, not a public speed); one boot per arm.

| Arm | KV | KV tokens | Decode tok/s at 0 / 8K / 32K | TTFT at 8K / 32K | Prefill tok/s at 32K |
|---|---|---:|---:|---:|---:|
| `X_Q_tp2_bf16kv` | BF16 | 427,508 | 53.10 / 50.65 / 46.17 | 3.41 / 14.62 s | 2,205 |
| `X_Q_tp2_k8v4` | `k8v4` | 1,007,184 | 51.36 / 47.63 / 38.90 | 3.46 / 15.28 s | 2,110 |

Against one card (greedy, previous generation: BF16 `Q0` 31.92 / 30.61 / 28.19, `k8v4` `Q2` 31.22 / 29.70 / 26.01), TP2 decodes 1.50× to 1.66× faster for one request; TTFT changes by −9% to +2%. Served PPL, `k8v4` against BF16 KV inside TP2: WT2 −0.02% [−0.24%, +0.19%], Code +0.18% [−0.38%, +0.75%], `long4k` cached **+0.08% [−0.06%, +0.23%]**, inside the 1% gate.

## 5. Telemetry (`telemetry_card1.{txt,json}`, `telemetry/`)

| Arm | Step | Mean power | Busy fraction | Busy clock | Peak package / VRAM |
|---|---|---:|---:|---:|---|
| `b1` BF16 | `ladder_sampled` (145 s) | 216.9 W | 94% | 2,500 MHz | 77 / 82 °C |
| `c1` `k8v4` | `ladder_sampled` (151 s) | 219.5 W | 95% | 2,529 MHz | 77 / 80 °C |
| `c2` `4bit_nc` | `ladder_sampled` (160 s) | 218.1 W | 96% | 2,552 MHz | 77 / 78 °C |
| `b3` BF16 | `ladder_sampled` (144 s) | 218.4 W | 94% | 2,512 MHz | 78 / 82 °C |
| BF16 KV (`Q_lq_bf16kv`) | `longqa` (85 s) | 229.9 W | 100% | 2,362 MHz | 77 / 78 °C |
| `k8v4` (`Q_lq_k8v4`) | `longqa` (90 s) | 228.3 W | 100% | 2,381 MHz | 77 / 78 °C |

Qwen runs near the 230 W cap: 217 to 220 W over the ladder and at the cap during the long prefills of `longqa`, where the clock drops to about 2.35 GHz. The arms share that limit, so the comparison holds; absolute rates on a card with a higher cap would differ. The TP2 session has no telemetry.

## 6. Findings

1. On Qwen3.8-27B, `k8v4` and `4bit_nc` KV are indistinguishable from a BF16 KV reboot by top-100 KLD (0.0035 and 0.0036 against 0.0033 nats at cached positions).
2. `k8v4` costs 7.5% to 7.7% decode at 32K with model-card sampling for 2.35× the KV tokens; `4bit_nc` costs 24% for 3.24×.
3. Qwen's scores vary across boots with BF16 KV as well (`DNR-054`), so TurboQuant is not the cause of `DNR-053`.
4. TP2 gives 1.50× to 1.66× single-request decode and holds 1,007,184 `k8v4` tokens; `k8v4` stays inside the PPL gate under TP2.

## Not tested

Repeat boots for TP2 arms; TP2 telemetry and sampled rates; TP2 `4bit_nc`; contexts above 32K in this generation; concurrency above 1; chat-template thinking traces for the sampled ladder; B60.

## Files

| File | Holds |
|---|---|
| `arms_card1.json`, `arms_longqa.json`, `arms_tp2.json` | Every arm record (model path replaced by the Hugging Face id) |
| `kld_vs_b1.{txt,json}` | §2 statistics |
| `kld_per_position_<arm>.json.gz` | Per position: KL lower bound, top-1 agreement, both actual-token logprobs; SHA-256 of the raw top-100 files |
| `paired_ppl_tp2.{txt,json}` | §4 paired PPL |
| `telemetry_card1.{txt,json}`, `telemetry_longqa.{txt,json}`, `telemetry/*.csv` | §5 summaries and raw 1 Hz samples |
| `prompt_sha256.json` | SHA-256 of the natural prompt token ids per depth |
