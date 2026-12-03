# Gemma-4-26B-A4B-it HF-INT4-G16 with `vllm-hf-int4-g16-xpu@v0.5.0`: compressed KV cache, sanitized summary

## Run shape

| Field | Value |
|---|---|
| Date | `2026-12-02` |
| Hardware | `1× Intel Arc Pro B70 (32 GB)`, `230 W` power cap, one request at a time. Idle host for arms started before 15:04 CET (+0100); later arms (repeat boots, release-tree checks, the battery) ran while an unrelated vLLM server was resident on the other card |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` (stock, no patches) |
| Plugin | `vllm-hf-int4-g16-xpu` v0.5.0 campaign tree: base `a10410267b1ecf008fafffe98bcd05216fa6cb1d` plus a working-tree diff with SHA-256 `5ac2e3cb986cb08e03840311db123bbb48401f491fd63211227a54c4183562aa` (recorded per arm in `arms_sanitized.json`) |
| Model | [`SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) revision `f216daa33b3b58263e8f168c53cbbcaf9755dc31` (base `google/gemma-4-26B-A4B-it` revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`). Every tensor checked against the published `tensor_sha256_manifest.json` before the campaign: `35,923/35,923` match |
| Serving flags | `HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto vllm serve --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --trust-remote-code --kv-cache-dtype <arm>`; long-context arms use `--max-model-len 262144` |
| Compile cache | Each arm has its own `VLLM_CACHE_ROOT`, except `G1w` (see finding 4) |
| Rates | Greedy, `ignore_eos`, 256 output tokens, `n=3` medians (long-context arms `n=1`). Greedy rates are for comparing arms (`exactness-only`), not model-card sampling |
| Harness | [`benchmarks/b70-hf-int4-g16-live-arms.py`](../../../benchmarks/b70-hf-int4-g16-live-arms.py); paired PPL with [`benchmarks/b70-paired-served-ppl.py`](../../../benchmarks/b70-paired-served-ppl.py) |

KV arm names: `k8v4` is `--kv-cache-dtype turboquant_k8v4` (8-bit K, 4-bit V). `4bit` is `turboquant_4bit_nc`. `rot1` rotates V by an orthonormal Hadamard matrix before quantizing (plugin default). `xmx1` decodes with the plugin's XMX kernel (plugin default). BF16 KV (`auto`) runs vLLM's `TRITON_ATTN` backend. Every TurboQuant arm runs the plugin's `Xe2TurboQuantAttentionBackend`.

## 1. Depth ladder, 32K maximum

| Arm | KV | Decode tok/s at 0 / 8K / 32K | TTFT at 8K / 32K | Prefill tok/s at 32K |
|---|---|---:|---:|---:|
| `G0` (Digit-DPAS off) | BF16 | 92.16 / 58.61 / 40.58 | 14.16 / 190.13 s | 169.7 |
| `G1` (reference) | BF16 | 92.19 / 58.57 / 40.58 | 12.03 / 181.55 s | 177.7 |
| `G2` rot0 xmx0 | `k8v4` | 95.71 / 71.05 / 47.17 | 4.27 / 44.65 s | 722.4 |
| `G6` rot0 xmx1 | `k8v4` | 95.38 / 83.05 / 71.94 | 4.26 / 44.64 s | 722.6 |
| **`G3` rot1 xmx1 (defaults)** | **`k8v4`** | **90.04 / 78.93 / 68.69** | **4.33 / 44.90 s** | **718.4** |
| `G5` rot0 xmx1 | `4bit` | 87.37 / 72.45 / 60.64 | 4.31 / 44.90 s | 718.4 |
| `G4` rot1 xmx1 | `4bit` | 83.87 / 70.01 / 58.84 | 4.37 / 45.08 s | 715.5 |

The 32K prompt is 32,258 tokens (ladder target 32,368). At 32K, the XMX decode kernel adds 52.5% over the Triton decode of the same backend (`G6` 71.94 against `G2` 47.17). Rotating V costs 4.5% (`G3` against `G6`) at 32K. The TTFT gain (181.55 s to 44.90 s) is the plugin backend's chunked prefill against `TRITON_ATTN`, not the KV format.

## 2. KV capacity counted by vLLM

| Maximum context | BF16 | `k8v4` | `4bit` |
|---|---:|---:|---:|
| 32,768 | 207,414 to 208,486 (varies by arm) | 198,486 to 198,872 (varies by arm) | 198,171 |
| 262,144 | 447,574 tokens (10.21 GiB) | 278,859 (10.16 GiB); 279,314 in `GL_k8v4_xmx0` | not run |

TurboQuant holds **fewer** tokens than BF16 on this model (`DNR-051`). vLLM 0.31 keeps the first 2 and last 2 layers of a non-hybrid model at BF16 under TurboQuant and offers no opt-out. Why the total falls below BF16 was not isolated. On Gemma-4 compressed KV is a speed route, not a capacity route.

## 3. Served perplexity, paired against `G1` (`paired_ppl_vs_G1_bf16kv.{txt,json}`)

Rows: 4 WikiText-2 and 4 code windows of 512 tokens (chat-template wrapped, scored from position 19), and 8 `long4k` rows of 4,096 tokens scored from position 512. The server prefills in 2,048-token chunks, so only `long4k` positions ≥ 2,048 attend over K/V read back from the cache (`long4k_cached`, 16,384 tokens). The 512-token rows never read the cache. 95% CIs: 32-token block bootstrap, 2,000 resamples. The campaign's KV quality gate (`1% gate` below): the upper bound of this CI for `long4k_cached` must stay at or below +1.0%.

| Arm | WT2 | Code | `long4k_cached` | `long4k_cached` vs `G1` |
|---|---:|---:|---:|---|
| `G1` BF16 | 24.82270 | 12.25578 | 12.34440 | reference |
| `G2` / `G6` `k8v4` rot0 | 24.80806 | 12.22381 | 12.43922 | +0.77% [−0.49%, +1.92%] |
| **`G3` `k8v4` rot1** | **24.80806** | **12.22381** | **12.30414** | **−0.33% [−1.10%, +0.44%]** |
| `G5` `4bit` rot0 | 24.80806 | 12.22381 | 12.44283 | +0.80% [−0.33%, +1.90%] |
| `G4` `4bit` rot1 | 24.80806 | 12.22381 | 12.34309 | −0.01% [−0.72%, +0.71%] |

CIs are on mean per-token NLL, shown as relative PPL (exp(ΔNLL) − 1). Every CI includes 0. The two unrotated arms fail the 1% gate (upper bounds +1.92% and +1.90%); the rotated arms pass (+0.44% and +0.71%). Paired rotation effect on `long4k_cached`: `k8v4` −1.09% (CI [−2.13%, −0.004%], `G3` against `G6`), `4bit` −0.80% (CI [−1.80%, +0.32%], `G4` against `G5`); see `paired_ppl_rotation.txt`.

All TurboQuant arms give the same WT2 and Code PPL to 5 decimals: those rows never read the cache, and every TurboQuant arm runs the same plugin prefill. They differ from `G1` by −0.06% and −0.26% because `G1` runs `TRITON_ATTN`. `G6` equals `G2` on every scored position: the XMX decode kernel is not used during prompt scoring.

## 4. Long context, 262,144 maximum (one B70)

| Arm | Depth | Decode tok/s | TTFT | Needle |
|---|---:|---:|---:|---|
| `GL_bf16_control` BF16 | 131,072 | 23.72 | 3,287.9 s | not run |
| **`GL_k8v4_defaults`** | 131,072 | **48.86** | **714.6 s** | found at 32K (prompt 32,733) and 128K (prompt 131,171) |
| `GL_k8v4_niah262k` | 262,016 | 45.24 (24 tokens) | 2,948.8 s | found |
| `GL_k8v4_xmx0` (Triton decode) | 131,072 | 20.13 | 713.0 s | |

`GL_k8v4_defaults` records `ok: false`: its third needle prompt, aimed at 262,144, was rejected with HTTP 400. The prompt was sized from a per-line token estimate; that it overshot the maximum is inferred from the fix, which tokenizes and trims the prompt and then succeeded. The harness now tokenizes and trims the needle prompt; `GL_k8v4_niah262k` is the rerun.

## 5. Per-item greedy battery

26 items (exact answers, code, 12 tool-call round trips, multi-turn, logprob probes), greedy, seed 4242, thinking off, with [`tools/eval-diff/eval_diff_and_tools_greedy_nothink.py`](../../../tools/eval-diff/eval_diff_and_tools_greedy_nothink.py). Each arm is a fresh boot with the plugin defaults and the route's tool parser (`--enable-auto-tool-choice --tool-call-parser gemma4`). The prompts are short, so this tests the compressed-KV decode path at shallow depth, not at 32K. Files: `battery/`.

| Arm | Passed | Against BF16: broken / fixed | McNemar p | Logprob top-1 (positions) | Mean top-k KL |
|---|---:|---|---:|---:|---:|
| `BG_bf16` | 20/26 | reference | | | |
| `BG_k8v4` | 19/26 | 2 / 1 | 1.0 | 8/8 | 2.97e-8 |
| `BG_4bit` | 18/26 | 2 / 0 | 0.5 | 8/8 | 7.52e-8 |

Both TurboQuant arms break the same two items, `tool.ticket.nested_metadata` and `tool.reminder.nested_recurrence`. In both, the tool call matches exactly and the follow-up text leaves out a required value (`open`, for example). `BG_k8v4` fixes `tool.email.arrays_and_body`. Because the BF16 arm runs vLLM's `TRITON_ATTN` and both TurboQuant arms run the plugin backend, this diff measures the KV format and the attention backend together; that the shared broken pair comes from the backend is an inference, not isolated. `BG_bf16` matches the v0.4.1 count on the same checkpoint (20/26, different battery file). Verbatim outputs: `battery/G_bf16_vs_k8v4.md`, `battery/G_bf16_vs_4bit.md`.

## 6. Release-tree check after the compile-cache fix

The campaign ran on plugin tree diff `5ac2e3cb…`. The release tree adds the fix that reads `HF_INT4_G16_MODE` and `HF_INT4_G16_BACKEND` inside the custom op at call time (tree diff `114d13eb8127727c1232890cf2f55f57172c3d3bfb95fdbb13dd9ab22157c1fa` on the same base). Four boots on the release tree, and one on the final release head, scored on the same 32,616 positions:

| Arm | Compile cache | Result |
|---|---|---|
| `F1_auto_sharedX` | new shared cache | Equals `G1` at 0 of 32,616 differing positions |
| `F2_w4a16_warmX` | `F1`'s warm cache | Differs from `F1` at 26,271 positions: WT2 24.69990, Code 12.14026, `long4k` 11.07523. The mode is no longer replayed from the cache |
| `F3_w4a16_fresh` | its own | Equals `F2` at every position; decode 92.09 / 58.55 / 40.48 tok/s, TTFT 12.27 / 182.10 s at 8K / 32K |
| `F4_k8v4_defaults_release` | its own | Equals `G3` at every position; decode 89.84 / 78.79 / 68.59 tok/s, TTFT 45.00 s at 32K |
| `V2_k8v4_defaults_final` | its own | Release head `61ca464` (clean tree), after the adversarial-review fixes. Equals `G3` at 0 of 32,616 differing positions; PPL only |

On this MoE model `w4a16` and `auto` differ by −0.50% WT2 (CI [−1.64%, +0.64%]) and −0.07% at cached `long4k` positions (CI includes 0), with TTFT +2% at 8K. Keep `auto`.

Full GPU test suite on one B70 inside the pinned image: `1064 passed, 1 skipped, 0 failed` in 508 s on the tree of arms `F1`–`F4`, `1066 passed, 1 skipped, 0 failed` in 516 s once the release branch added the XPU-only attention-backend registration and its test, `1067 passed, 1 skipped, 0 failed` in 500 s once it added a compiled-graph test of the call-time mode fix, and `1072 passed, 1 skipped, 0 failed` in 501 s at the release head `61ca464`, which adds the adversarial-review fixes and their tests. One run in between (`b933552`) failed 1 test that asserted the old `HF_INT4_G16_BIASCORR_MODE` contract; the test was rewritten (`campaign_checks.json`; the skip needs a file from the cookbook checkout).

## 7. Findings

1. **Use `turboquant_k8v4` with the plugin defaults for speed at depth.** Decode 68.69 against 40.58 tok/s at 32K (1.69×) and 48.86 against 23.72 at 128K (2.06×); served PPL at cached positions −0.33% (CI includes 0).
2. **Do not use it for capacity on this model.** It holds 278,859 tokens against 447,574 for BF16 at a 262K maximum (`DNR-051`).
3. **Rotation is a quality setting, not a speed setting.** It costs 4.5% decode at 32K and moves `long4k_cached` by −1.09% for `k8v4`.
4. **`G1w` (`HF_INT4_G16_MODE=w4a16`) measured nothing.** It shared `G1`'s compile cache and reproduced `G1` on every scored position while logging `mode=w4a16`. vLLM's compile-cache key omits plugin environment variables and Dynamo had baked the mode into the graph (`DNR-050`). v0.5.0 reads the mode at call time; section 6 shows the warm-cache boot now measures the requested mode.
5. **Digit-DPAS (MoE experts) cuts TTFT at 8K from 14.16 to 12.03 s** (`G0` against `G1`) and leaves decode unchanged; WT2 moves −0.42% with a CI that includes 0.

Boot times in `arms_sanitized.json` are polled every 3 s, so arms often share a value.

## Files

- `battery/`: sanitized battery runs (`B*.battery.json`, `base_url` replaced) and paired diffs (`*_vs_*.md` verbatim, `.json` machine-readable).
- `arms_sanitized.json`: every arm: env, KV dtype, maximum context, vLLM KV capacity lines, served PPL, each ladder run, needles, `ok` and any error.
- `paired_ppl_vs_G1_bf16kv.txt` and `.json`: paired PPL with CIs for every arm against `G1`.
- `campaign_checks.json`: plugin test-suite result lines, the tensor-manifest check, corpus metadata hashes and compile-artifact sizes.
- `paired_ppl_repeats.txt` and `.json`: repeat-boot and same-boot comparisons. Every paired JSON also records, per domain, how many positions differ from its reference (for `long4k`, how many never read the cache) and each arm's SHA-256 of per-position NLL.
- `paired_ppl_rotation.txt`: rotated against unrotated V, same KV dtype.
- PPL corpus: `corpus_gemma4_chatcal.pt`, SHA-256 `af88667311fc872137b0f662e1af0fec3adc4eecfb2a13bbdd6cb784167d6db4`, the `--chat-template` corpus of the published checkpoint (`eval_start_pos = 19`). Published as `ppl_rows.json` (SHA-256 `c7e6b7299fb8e041b48a3c9450cb54fe9b34b6c5180caca1c4afca86a1c4957c`): the exact rows the PPL step reads (the first 64 calibration rows that build `long4k`, and the WT2 and Code eval rows). Pass it to the harness as `--corpus`.
