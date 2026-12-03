# Nanbeige4.3-33B HF-INT4-G16 with `vllm-hf-int4-g16-xpu@v0.5.0`: compressed KV cache, sanitized summary

## Run shape

| Field | Value |
|---|---|
| Date | `2026-12-02` |
| Hardware | `1× Intel Arc Pro B70 (32 GB)`, `230 W` power cap, one request at a time. Idle host for arms started before 15:04 CET (+0100); later arms (repeat boots, release-tree checks, the battery) ran while an unrelated vLLM server was resident on the other card |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` (stock, no patches) |
| Plugin | `vllm-hf-int4-g16-xpu` v0.5.0 campaign tree: base `a10410267b1ecf008fafffe98bcd05216fa6cb1d` plus a working-tree diff with SHA-256 `5ac2e3cb986cb08e03840311db123bbb48401f491fd63211227a54c4183562aa` |
| Model | [`SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ) revision `51a0a8570b82715f057f47e700ceb03e1fbb781a` (base `Nanbeige/Nanbeige4.3-33B` revision `df919e1e2cf077a22204c78b6c826bf3db18bc08`). Every tensor checked against the published manifest before the campaign: `1,199/1,199` match |
| Serving flags | `HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto vllm serve --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --trust-remote-code --kv-cache-dtype <arm>`; the BF16 reference uses `--max-model-len 16384` |
| Compile cache | Each arm has its own `VLLM_CACHE_ROOT` |
| Rates | Greedy, `ignore_eos`, 256 output tokens, `n=3` medians (`NL` `n=1`). Greedy rates are for comparing arms (`exactness-only`), not model-card sampling |
| Harness | [`benchmarks/b70-hf-int4-g16-live-arms.py`](../../../benchmarks/b70-hf-int4-g16-live-arms.py); paired PPL with [`benchmarks/b70-paired-served-ppl.py`](../../../benchmarks/b70-paired-served-ppl.py) |

KV arm names: `k8v4` is `--kv-cache-dtype turboquant_k8v4`, `4bit` is `turboquant_4bit_nc`, `rot1` rotates V (plugin default). BF16 KV (`auto`) runs vLLM's `TRITON_ATTN`; TurboQuant arms run the plugin's `Xe2TurboQuantAttentionBackend` unless the arm sets `HF_INT4_G16_XE2_TQ_ATTN=0`.

## 1. Capacity: BF16 KV does not fit 32K on one card

`N0_bf16kv_digitoff` at `--max-model-len 32768` did not boot. vLLM: "6.5 GiB KV cache is needed, which is larger than the available KV cache memory (4.51 GiB) ... the estimated maximum model length is 22720". The BF16 reference (`N0_bf16kv_16k`) therefore runs at a 16K maximum.

| KV | KV tokens counted by vLLM | Largest maximum context that boots |
|---|---:|---:|
| BF16 | 22,784 (at a 16K maximum) | 22,720 (vLLM's estimate) |
| `k8v4` | 52,704 | not probed; 32,768 measured |
| `4bit` | 70,624 | 65,536 measured; 98,304 and 131,072 fail (vLLM's estimate: 70,592) |

## 2. Depth ladder, 32K maximum

| Arm | KV | Decode tok/s at 0 / 8K / 32K | TTFT at 8K / 32K | Prefill tok/s at 32K |
|---|---|---:|---:|---:|
| `N0` (reference, 16K maximum) | BF16 | 28.42 / 25.95 / — | 4.04 s / — | — |
| **`N2` rot1 (defaults)** | **`k8v4`** | **26.99 / 23.96 / 18.25** | **4.35 / 25.92 s** | **1,243** |
| `N3` rot0 | `4bit` | 26.65 / 21.67 / 14.01 | 4.33 / 26.08 s | 1,236 |
| `N4` rot1 | `4bit` | 26.00 / 21.30 / 13.79 | 4.39 / 26.33 s | 1,224 |

The 32K prompt is 32,221 tokens. At 32K, `4bit` decodes 24% slower than `k8v4` (13.79 against 18.25 tok/s).

## 3. Served perplexity, paired against `N0` (`paired_ppl_vs_N0_bf16kv.{txt,json}`)

Rows: 4 WikiText-2 and 4 code windows of 512 tokens (scored from position 1), and 8 `long4k` rows of 4,096 tokens scored from position 512. Only `long4k` positions ≥ 2,048 read K/V back from the cache (`long4k_cached`, 16,384 tokens); the 512-token rows never do. 95% CIs: 32-token block bootstrap, 2,000 resamples, shown as exp(ΔNLL) − 1. The campaign's KV quality gate (`1% gate` below): the upper bound of this CI for `long4k_cached` must stay at or below +1.0%.

| Arm | WT2 | Code | `long4k_cached` | `long4k_cached` vs `N0` |
|---|---:|---:|---:|---|
| `N0` BF16 | 34.51116 | 6.74102 | 10.77951 | reference |
| **`N2` `k8v4` rot1** | **34.50558** | **6.73366** | **10.79624** | **+0.16% [−0.21%, +0.55%]** |
| `N3` `4bit` rot0 | 34.51116 | 6.74102 | 10.85572 | +0.71% [+0.29%, +1.14%] |
| `N4` `4bit` rot1 | 34.51116 | 6.74102 | 10.80793 | +0.26% [−0.16%, +0.68%] |
| `ND1` `4bit`, vLLM's TurboQuant backend | 34.51116 | 6.74102 | 10.83925 | +0.55% [+0.13%, +1.01%] |
| `ND2` `k8v4` rot1, second boot | 34.51116 | 6.74102 | 10.78075 | +0.01% [−0.32%, +0.36%] |
| `ND3` `k8v4`, vLLM's TurboQuant backend | 34.51116 | 6.74102 | 10.84155 | +0.58% [+0.15%, +0.99%] |

Two `4bit` arms fail the 1% gate on the CI upper bound: the plugin backend without rotation (`N3`, +1.14%) and vLLM's own TurboQuant backend (`ND1`, +1.01%). Both CIs exclude 0. The plugin's rotated `4bit` (`N4`) passes.

**Reproducibility.** Five of six compressed-KV boots (`N3`, `N4`, `ND1`, `ND2`, `ND3`) give the same score as the BF16 boot `N0` on every WT2 and Code position, which never read the cache. `ND2`'s first `long4k` difference from `N0` is at scored index 1,537 (position 2,049), the first cached position. The first `k8v4` boot (`N2`) is the exception: it differs from its repeat `ND2` at 2,023 of 2,044 WT2 positions and 28,295 of 28,672 `long4k` positions (`paired_ppl_repeats.json`), so its whole forward pass changed, not only the cache reads. The same per-boot variation shows on Qwen3.8-27B, where two passes inside one boot repeated identically at every position (per-token NLL stored to 1e-5 nats); the cause has not been found (`DNR-053`). `N2` and `ND2` both land slightly above BF16 (+0.16% and +0.01% at cached positions) with overlapping CIs that include 0.

`ND3` shows that the plugin backend is the better `k8v4` path: vLLM's own TurboQuant backend moves PPL at cached positions by +0.58% with a CI that excludes 0.

## 4. 64K context on one B70 (`NL_4bit_64k`)

`turboquant_4bit_nc` with plugin defaults at `--max-model-len 65536` (70,624 KV tokens):

| Test | Prompt tokens | TTFT | Decode tok/s | Result |
|---|---:|---:|---:|---|
| Ladder at 64K | 65,020 | 76.5 s | 9.35 | |
| Needle at 32K | 32,699 | 26.9 s | 13.83 (24 tokens) | found |
| Needle at 64K | 65,342 | 77.5 s | 9.44 (24 tokens) | found |

`NL_4bit_98k` and `NL_4bit_131k` did not boot (KV needed 6.21 and 8.28 GiB, 4.46 GiB available).

## 5. Per-item greedy battery

26 items (exact answers, code, 12 tool-call round trips, multi-turn, logprob probes), greedy, seed 4242, thinking off, with [`tools/eval-diff/eval_diff_and_tools_greedy_nothink.py`](../../../tools/eval-diff/eval_diff_and_tools_greedy_nothink.py). Each arm is a fresh boot with the plugin defaults and the route's tool parser (`--enable-auto-tool-choice --tool-call-parser qwen3_coder`). The prompts are short, so this tests the compressed-KV decode path at shallow depth, not at 32K. Files: `battery/`.

| Arm | Passed | Against BF16: broken / fixed | McNemar p | Logprob top-1 (positions) | Mean top-k KL |
|---|---:|---|---:|---:|---:|
| `BN_bf16_16k` (16K maximum) | 21/26 | reference | | | |
| `BN_k8v4` | 20/26 | 1 / 0 | 1.0 | 8/8 | 2.89e-5 |
| `BN_4bit` | 21/26 | 0 / 0 | 1.0 | 8/8 | 1.48e-5 |

The one broken item, `tool.currency.string_number_date`, makes the exact tool call and gives the right amount, but writes `1,330.12` where the grader requires the substring `1330.12`. Verbatim outputs: `battery/N_bf16_vs_k8v4.md`, `battery/N_bf16_vs_4bit.md`.

## 6. Findings

1. **Use `turboquant_k8v4` to serve past 22K on one card.** It holds 52,704 tokens against 22,784 for BF16, decodes 18.25 tok/s at 32K, and moves PPL at cached positions by +0.16% and +0.01% in two boots (both CIs include 0).
2. **Use `turboquant_4bit_nc` with the default rotation only past what `k8v4` holds.** It reached 65,536 tokens and found the needle at 65,342. Unrotated `4bit` fails the 1% gate.

## Files

- `battery/`: sanitized battery runs (`B*.battery.json`, `base_url` replaced) and paired diffs (`*_vs_*.md` verbatim, `.json` machine-readable).
- `arms_sanitized.json`: every arm, including the three that did not boot, with vLLM's capacity error.
- `paired_ppl_vs_N0_bf16kv.txt` and `.json`: paired PPL with CIs for every arm against `N0`.
- `campaign_checks.json`: plugin test-suite result lines, the tensor-manifest check and corpus metadata hashes.
- `paired_ppl_repeats.txt` and `.json`: repeat-boot and same-boot comparisons. Every paired JSON also records, per domain, how many positions differ from its reference (for `long4k`, how many never read the cache) and each arm's SHA-256 of per-position NLL.
- PPL corpus: `corpus_512x512.pt`, SHA-256 `5261e747c3db8491ab5f59ff3de4027663b04353a0f07c276a41065932748b75` (WT2 eval rows SHA-256 `0570e894…`, code eval rows `f905ad47…`, as recorded in the corpus metadata). Published as `ppl_rows.json` (SHA-256 `9ea520aad843592d8c1cebae321f0e7e0ea755cd2c8aa7a47d93e608ebd13c79`): the exact rows the PPL step reads (the first 64 calibration rows that build `long4k`, and the WT2 and Code eval rows). Pass it to the harness as `--corpus`.
