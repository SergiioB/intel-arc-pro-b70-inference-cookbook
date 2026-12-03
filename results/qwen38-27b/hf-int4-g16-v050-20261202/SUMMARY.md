# Qwen3.8-27B HF-INT4-G16 with `vllm-hf-int4-g16-xpu@v0.5.0`: compressed KV cache, sanitized summary

## Run shape

| Field | Value |
|---|---|
| Date | `2026-12-02` |
| Hardware | `1× Intel Arc Pro B70 (32 GB)`, `230 W` power cap, one request at a time. Idle host for arms started before 15:04 CET (+0100); later arms (repeat boots, release-tree checks, the battery) ran while an unrelated vLLM server was resident on the other card |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` (stock, no patches) |
| Plugin | `vllm-hf-int4-g16-xpu` v0.5.0 campaign tree: base `a10410267b1ecf008fafffe98bcd05216fa6cb1d` plus a working-tree diff with SHA-256 `5ac2e3cb986cb08e03840311db123bbb48401f491fd63211227a54c4183562aa` |
| Model | [`SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ) revision `6f9d85979264f248c360957e17994a20ca4ce5dd`. Every tensor checked against the published `tensor_sha256_manifest.json`: `2,191/2,191` match |
| Serving flags | `HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto vllm serve --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --trust-remote-code --kv-cache-dtype <arm>`; `QL` uses `--max-model-len 262144` |
| Compile cache | Each arm has its own `VLLM_CACHE_ROOT` |
| Rates | Greedy, `ignore_eos`, 256 output tokens, `n=3` medians (`QL` `n=1`). Greedy rates are for comparing arms (`exactness-only`), not model-card sampling |
| Harness | [`benchmarks/b70-hf-int4-g16-live-arms.py`](../../../benchmarks/b70-hf-int4-g16-live-arms.py); paired PPL with [`benchmarks/b70-paired-served-ppl.py`](../../../benchmarks/b70-paired-served-ppl.py) |

KV arm names: `k8v4` is `--kv-cache-dtype turboquant_k8v4`, `4bit` is `turboquant_4bit_nc`, `rot1` rotates V (plugin default). BF16 KV (`auto`) runs vLLM's `TRITON_ATTN`; TurboQuant arms run the plugin's `Xe2TurboQuantAttentionBackend` unless the arm sets `HF_INT4_G16_XE2_TQ_ATTN=0`. Qwen3.8-27B is hybrid: only its full-attention layers hold KV, and vLLM keeps no boundary layers at BF16 for hybrid models.

## 1. Depth ladder and capacity, 32K maximum

| Arm | KV | KV tokens counted by vLLM | Decode tok/s at 0 / 8K / 32K | TTFT at 32K | Prefill tok/s at 8K / 32K |
|---|---|---:|---:|---:|---:|
| **`Q0` (reference, `auto` = W4A8 prefill)** | BF16 | 96,779 | 31.92 / 30.61 / 28.19 | 15.58 s | 2,393 / 2,069 |
| `Q1w` (`HF_INT4_G16_MODE=w4a16`) | BF16 | 96,017 | 31.91 / 30.59 / 28.19 | 25.54 s | 1,384 / 1,262 |
| **`Q2` rot1 (defaults)** | **`k8v4`** | **227,651** | **31.22 / 29.70 / 26.01** | **16.85 s** | 2,326 / 1,913 |
| `Q3` rot0 | `4bit` | 313,636 | 31.10 / 27.95 / 21.59 | 16.83 s | 2,336 / 1,915 |
| `Q4` rot1 | `4bit` | 313,636 | 30.74 / 27.66 / 21.37 | 16.97 s | 2,317 / 1,899 |

The 32K prompt is 32,230 tokens. `k8v4` holds 2.35× the BF16 tokens and costs 7.7% decode at 32K. `4bit` holds 3.24× and costs 24%.

## 2. Served perplexity, paired against `Q0` (`paired_ppl_vs_Q0_bf16kv.{txt,json}`)

Rows: 4 WikiText-2 and 4 code windows of 512 tokens (scored from position 1), and 8 `long4k` rows of 4,096 tokens scored from position 512. Only `long4k` positions ≥ 2,048 read K/V back from the cache (`long4k_cached`, 16,384 tokens); the 512-token rows never do. 95% CIs: 32-token block bootstrap, 2,000 resamples. The campaign's KV quality gate (`1% gate` below): the upper bound of this CI for `long4k_cached` must stay at or below +1.0%.

| Arm | WT2 | Code | `long4k_cached` | `long4k_cached` vs `Q0` |
|---|---:|---:|---:|---|
| `Q0` BF16 | 7.89374 | 2.51488 | 4.12978 | reference |
| `Q1w` BF16, W4A16 prefill | 7.88823 | 2.51845 | 4.12353 | −0.15% [−0.29%, −0.01%] |
| **`Q2` `k8v4` rot1** | **7.89374** | **2.51488** | **4.13240** | **+0.06% [−0.09%, +0.22%]** |
| `QD3` `k8v4` rot1, second boot | 7.89374 | 2.51488 | 4.13240 | +0.06% [−0.09%, +0.22%] (equal to `Q2` to 5 decimals; 41 of 32,760 positions differ) |
| `Q3` `4bit` rot0 | 7.89234 | 2.51790 | 4.13041 | +0.02% [−0.19%, +0.23%] |
| `Q4` `4bit` rot1 | 7.88866 | 2.52157 | 4.12574 | −0.10% [−0.28%, +0.08%] |
| `QD1` `4bit` rot1, second boot | 7.88565 | 2.52540 | 4.12953 | −0.01% [−0.19%, +0.17%] |
| `QD2` `4bit`, vLLM's TurboQuant backend | 7.89010 | 2.53347 | 4.12792 | −0.04% [−0.25%, +0.16%] |
| `QD4` `4bit` rot1, fifth boot, scored twice | 7.88349 | 2.51484 | 4.12860 | −0.03% [−0.20%, +0.13%] |

## 3. Reproducibility

- **Within one boot, scoring repeats exactly** (per-token NLL stored to 1e-5 nats). `QD4` scored every row twice in the same boot: 0 of 32,760 positions differ between the passes (`paired_ppl_repeats.json`).
- **Across boots, `turboquant_4bit_nc` changes at every position.** Five boots gave five WT2 values (7.88349 to 7.89234), and they differ from the first scored position on, including the 512-token rows that never read the cache. vLLM's own TurboQuant backend (`QD2`, `HF_INT4_G16_XE2_TQ_ATTN=0`) varies the same way. Something set at boot outside the cache read path changes; the cause has not been found (`DNR-053`).
- **`turboquant_k8v4` varied much less, but did vary.** `Q2` equals `Q0` on every WT2 and Code position, and its first `long4k` difference from `Q0` is at scored index 1,537 (position 2,049), the first cached position. A second boot (`QD3`) agrees with `Q2` to 5 decimals on every domain but differs at 41 of 32,760 positions (WT2 4, Code 1, `long4k` 36), 20 of which never read the cache (all 5 WT2 and Code positions and 15 of the 36 `long4k` positions) (`paired_ppl_repeats.json`). On Nanbeige4.3-33B one of two `k8v4` boots differed at almost every position.
- Every `long4k_cached` CI above includes 0, so the boot-to-boot spread is inside the measured noise. Compare KV dtypes with paired CIs, not by bit equality of single boots.

## 4. 262,144 context on one B70 (`QL_4bit_defaults`)

`turboquant_4bit_nc` with plugin defaults, 394,688 KV tokens:

| Test | Prompt tokens | TTFT | Decode tok/s | Result |
|---|---:|---:|---:|---|
| Ladder at 128K | 130,954 | 117.7 s | 10.94 | |
| Needle at 32K | 32,694 | 17.3 s | 21.33 (24 tokens) | found |
| Needle at 128K | 131,002 | 118.3 s | 11.07 (24 tokens) | found |
| Needle at 262,044 | 261,950 | 367.9 s | 6.73 (24 tokens) | found |

A 262K `k8v4` boot was not run. At a 32K maximum `k8v4` counts 227,651 tokens, so it should hold about 220K at a 262K maximum (inferred, not measured).

## 5. Per-item greedy battery

26 items (exact answers, code, 12 tool-call round trips, multi-turn, logprob probes), greedy, seed 4242, thinking off, with [`tools/eval-diff/eval_diff_and_tools_greedy_nothink.py`](../../../tools/eval-diff/eval_diff_and_tools_greedy_nothink.py). Each arm is a fresh boot with the plugin defaults and the route's tool parser (`--enable-auto-tool-choice --tool-call-parser qwen3_xml`). The prompts are short, so this tests the compressed-KV decode path at shallow depth, not at 32K. Files: `battery/`.

| Arm | Passed | Against BF16: broken / fixed | McNemar p | Logprob top-1 (positions) | Mean top-k KL |
|---|---:|---|---:|---:|---:|
| `BQ_bf16` | 22/26 | reference | | | |
| `BQ_k8v4` | 22/26 | 0 / 0 | 1.0 | 8/8 | 1.44e-4 |
| `BQ_4bit` | 22/26 | 0 / 0 | 1.0 | 8/8 | 1.59e-6 |

No item changes pass state under either compressed KV dtype. Verbatim outputs: `battery/Q_bf16_vs_k8v4.md`, `battery/Q_bf16_vs_4bit.md`.

## 6. Findings

1. **Use `turboquant_k8v4` up to about 220K tokens (inferred; a 262K `k8v4` boot was not run).** 2.35× the BF16 capacity, scores equal to 5 decimals in both boots, PPL at cached positions +0.06% (CI includes 0), 7.7% slower decode at 32K.
2. **Use `turboquant_4bit_nc` only past that.** It served 262,144 tokens and found the needle at 262,044, but decodes 24% slower than BF16 KV at 32K (18% slower than `k8v4`) and its scores change from boot to boot (by up to 0.11% WT2 PPL).
3. **Keep `HF_INT4_G16_MODE=auto` for dense models** (`DNR-052`). `w4a16` prefill is 42% slower at 8K (1,384 against 2,393 tok/s) for −0.15% PPL at cached positions.

## Files

- `battery/`: sanitized battery runs (`B*.battery.json`, `base_url` replaced) and paired diffs (`*_vs_*.md` verbatim, `.json` machine-readable).
- `arms_sanitized.json`: every arm: env, KV dtype, maximum context, vLLM KV capacity lines, served PPL, each ladder run, needles, `ok` and any error.
- `paired_ppl_vs_Q0_bf16kv.txt` and `.json`: paired PPL with CIs for every arm against `Q0`.
- `campaign_checks.json`: plugin test-suite result lines, the tensor-manifest check, corpus metadata hashes and compile-artifact sizes.
- `paired_ppl_repeats.txt` and `.json`: repeat-boot and same-boot comparisons. Every paired JSON also records, per domain, how many positions differ from its reference (for `long4k`, how many never read the cache) and each arm's SHA-256 of per-position NLL.
- PPL corpus: `corpus_256k_pinned.pt`, SHA-256 `33a4626c98ecfee70c3116df20470ef9bb50e5431f9845e3f983169bb3712c26` (WT2 eval rows SHA-256 `14049ba0…`, code eval rows `6c3a613f…`, as recorded in the corpus metadata). Published as `ppl_rows.json` (SHA-256 `10392617d5f7157ea1e200457aa71a151e0bc734b88720835a6d1b1a006b87bd`): the exact rows the PPL step reads (the first 64 calibration rows that build `long4k`, and the WT2 and Code eval rows). Pass it to the harness as `--corpus`.
