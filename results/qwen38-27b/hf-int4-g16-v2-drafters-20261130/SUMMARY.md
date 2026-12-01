# Qwen3.8-27B optimized drafters: reduced INT4 heads and an INT4 DFlash2 body (2026-11-30)

Sanitized public receipt bundle for the 2026-11-30 draft-head sweep on one Intel Arc Pro B70 at a 230 W cap. Hostnames, private absolute paths, PCI addresses, device-node names, hardware-monitor node names, render-group numeric IDs, and private IP addresses were removed. The measurements themselves were not edited.

Two draft artifacts were built and measured against the HF-INT4-G16 GPTQ target: a 32,768-row INT4 draft head (`C-INT4`) that shrinks the MTP draft step from 0.560 GB to 0.315 GB, and an INT4 body for DFlash2 (`DFlash2-HFG16`) that shrinks the drafter body from 3.33 GB to 0.885 GB. The head ties the BF16-head control on speed (57.09 vs 56.60 tok/s at 0K, inside the repetition spread) and makes the draft step 0.245 GB smaller, with no measured context gain; the INT4 DFlash2 body does not beat a plain MTP2 arm, and the BF16 DFlash2 arms do not serve at all in this launch shape.

## Measured shape

| Field | Value |
|---|---|
| Target model | `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` revision `e7565b005d3e994f5068192848e1d5939428e6ca` |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` |
| Plugin | out-of-tree `hf-int4-g16-xpu` 0.3.0 read-only working tree plus the Wave-8 draft-head patch; DFlash2 arms add `plugin-dflash2-layer-offset.diff` |
| Draft head | `lm_head_hfg16_int4_k32768.safetensors`, 89,523,448 B, sha256 `dc5ec3fd2e0319ca8ab70969b5320a35b6c60fa5e35d056fc460ac0e27fd1bef` |
| DFlash2 INT4 body | 45 modules, 885,401,600 B from 3,329,228,800 B BF16 |
| GPU | one Intel Arc Pro B70, 230 W cap, 2,800 MHz ceiling |
| Serving shape | concurrency 1, `--max-num-seqs 4`, `--gpu-memory-utilization 0.95`, `--max-num-batched-tokens 8192`, `--kv-cache-dtype fp8`, prefix cache disabled |
| Public speed sampling | model-card thinking: temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, presence penalty 0.0, repetition penalty 1.0, `enable_thinking=true`, seed base 4242 |
| Depth-bench shape | depths 0 / 8K / 32K, 3 repetitions per depth, 512 maximum output tokens; the champion also ran 128K |
| Host-quiet gate | `host_busy_frac_before <= 0.15` and no other inference container; medians use quiet rows only |

Every cell below ends inside reasoning: 512 completion tokens, 512 reasoning tokens, empty final `content`. These are reasoning-token decode rates, not finished-answer throughput.

## What the two artifacts are

| Artifact | Bytes per draft step | Against BF16 | CPU evidence |
|---|---:|---:|---|
| BF16 full head (248,320 rows) | 2,542,796,800 | 1.00× | reference |
| BF16 32,768-row head | 335,544,320 | 7.58× smaller | reference |
| `C-INT4` 32,768-row head | **89,260,032** | **28.49× smaller** than the full head, 3.76× than the 32K BF16 head | bit-equal to the full-head file sliced by `id_map` on `q_pack`, `u_pack`, `d_row`; 4,096-row pack/unpack round trip with zero code difference; min row cosine 0.9967, mean 0.9969 on stand-in hidden states |
| DFlash2 BF16 body | 3,329,228,800 | 1.00× | reference |
| DFlash2 INT4 body | **885,401,600** | 3.76× smaller | 45 modules, 45 probes, relative output error 0.0752–0.0801, min row cosine 0.9951; the BF16 remainder shard matches the source exactly |

With `C-INT4`, the whole MTP draft step drops from 0.560 GB to 0.315 GB (10.8× smaller than the 3.39 GB base step). The head covers 32,768 of the 248,320 vocabulary rows; every logit outside those rows is `-inf` and the argmax maps through `id_map`, so the head is exact for the sampled candidate set it is used for and lossy for the rows it does not carry.

## Tier 1 and Tier 2 results

Medians over n=3 quiet rows, model-card thinking sampling, 512 output tokens. `acc` is the mean acceptance length and `per-pos` the weighted acceptance at each speculative position.

| Arm | Tier | K | Draft head | Draft body | DECODE_MAX_M | acc | per-pos | tok/s 0K | tok/s 8K | tok/s 32K | J/token 0K |
|---|---|---|---:|---|---|---:|---|---:|---:|---:|---:|
| `c-mtp2` (control) | 1 | 2 | top-k 32K BF16 | BF16 MTP | 4 | 2.2984 | 0.7646, 0.5339 | 56.60 | 53.32 | 46.88 | 4.075 |
| **`cint4-mtp2`** | 1 | 2 | **C-INT4 32K** | BF16 MTP | 4 | 2.2547 | 0.7444, 0.5103 | **57.09** | **53.35** | 45.19 | **4.041** |
| `cint4-mtp3` | 1 | 3 | C-INT4 32K | BF16 MTP | 4 | 2.5109 | 0.7232, 0.4791, 0.3089 | 55.72 | 52.96 | 47.93 | 4.142 |
| `df2hfg-k3-c4` | 2 | 3 | C-INT4 32K | **INT4 DFlash2** | 4 | 2.7165 | 0.7824, 0.5516, 0.3826 | 54.52 | 53.09 | **49.73** | 4.231 |
| `df2hfg-k5-c4` | 2 | 5 | C-INT4 32K | INT4 DFlash2 | 8 | 3.0981 | 0.7728, 0.5222, 0.3621, 0.2561, 0.1848 | 53.79 | 47.69 | 43.20 | 4.287 |
| `cint4-mtp4-dmm8` | 2 | 4 | C-INT4 32K | BF16 MTP | 8 | 2.7520 | 0.7370, 0.4861, 0.3151, 0.2139 | 52.54 | 52.10 | 48.58 | 4.390 |
| `cint4-mtp5-dmm8` | 2 | 5 | C-INT4 32K | BF16 MTP | 8 | 2.9701 | 0.7371, 0.5036, 0.3350, 0.2296, 0.1646 | 48.63 | 48.89 | 44.50 | 4.743 |
| `df2hfg-k7-c4` | 2 | 7 | C-INT4 32K | INT4 DFlash2 | 8 | 3.3514 | 0.7799, 0.5521, 0.3846, 0.2556, 0.1730, 0.1196, 0.0865 | 43.31 | 39.74 | 38.71 | 5.316 |

Two shape differences matter when reading this table. The MTP arms served the 131,584-token rung; the three DFlash2 arms failed that rung on KV admission and served at 65,536 tokens with fp8 KV. The depth cells are identical work, the context ceilings are not.

Wider speculation does not pay on this stack: acceptance length rises from 2.25 (K=2) to 3.35 (K=7) but each extra verify row costs more than the extra accepted tokens buy, so K=2 wins at 0K and K=3 K=7 only claw back ground at 32K (inferred cause: the verify step is cheaper relative to the KV read at depth; not isolated).

## Champion, and the honest tie

Champion by the stated rule (maximum median decode tok/s at depth 0 among engaged rc=0 screen arms with at least two quiet rows, tie-break at 32K) is `cint4-mtp2` at 57.09 tok/s.

The 0.49 tok/s edge over the `c-mtp2` control is inside the repetition spread and must not be sold as a speed win:

| Arm | 0K repetitions | Median |
|---|---|---:|
| `c-mtp2` control | 55.82, 56.60, 57.52 | 56.60 |
| `cint4-mtp2` | 55.19, 57.09, 58.59 | 57.09 |

Read the two arms as tied on speed. Both arms launched at 131,584 tokens (`c-mtp2` control rc 0 at the same `MAXLEN`). `cint4-mtp2` frees 0.245 GB per draft step; no context or KV-capacity gain was measured from that saving.

### Champion depth ladder, including 128K

| Depth | Prompt tokens | n | TTFT s | TTFT-derived prefill tok/s | Decode tok/s | J/token |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 108 | 3 | 0.154 | 701.3 | **57.09** | 4.041 |
| 8K | 8,016 | 3 | 3.475 | 2,306.8 | **53.35** | 4.302 |
| 32K | 32,592 | 3 | 18.803 | 1,733.4 | **45.19** | 5.083 |
| 128K | 130,896 | 3 | 156.23 | 837.8 | **34.12** | 6.735 |

The 128K cell ran in its own arm (`cint4-mtp2-deep`) at repetitions 35.44 / 34.12 / 34.01 tok/s. TTFT-derived prefill is `usage.prompt_tokens / TTFT` and is not isolated engine-native prefill.

## Greedy exactness: 3 of 3 drafted == serial

Same server flags, same prompts, temperature 0, thinking off. Visible-content SHA-256 and reasoning SHA-256 matched in every compared cell:

| Depth | Prompt tokens | Content exact | Reasoning exact | Drafted tok/s | Serial tok/s |
|---|---|---:|---:|---:|---:|
| 0 | 68 | yes | yes | 67.87 | 31.43 |
| 8K | 7,976 | yes | yes | 63.94 | 30.16 |
| 32K | 32,552 | yes | yes | 56.93 | 28.11 |

The greedy rates are exactness diagnostics only. The serial column is the same-session undrafted control at identical flags, and the pair is what makes the MTP2 arm's text claim checkable; it is not a public speed claim. Depth 128K has no greedy pair, so the 128K rate is a speed-only observation.

## DFlash2-HFG16 K=3: capacity win, speed loss

`df2hfg-k3-c4` combines the INT4 DFlash2 body (0.885 GB) with the `C-INT4` head and serves at `--max-model-len 65536` with fp8 KV. It reaches 54.52 tok/s at 0K and **49.73 tok/s at 32K**, the best 32K rate of any arm measured here, but it is 2.57 tok/s behind the champion at 0K.

One of its nine cells failed the host-quiet gate: the 0K repetition 1 ran at 50.44 tok/s with `host_busy_frac_before` 0.3001 (a niced build overlapped the arm), so the 0K median comes from the two quiet rows, 54.51 and 54.52 tok/s.

DFlash2 in BF16 does not serve in this launch shape (see below), so the INT4 body is the only DFlash2 evidence at all — and its acceptance length (2.72 at K=3) is only marginally above MTP3 (2.51) while the pass costs more per step.

## BF16 DFlash2 does not serve here

All four BF16-body DFlash2 arms (`df2-k3-c4`, `df2-k5-c4`, `df2-k7-c4`, `df2-k7-stock`) failed engine start at all three launch rungs (`131584`, `65536`, `36864`):

```text
ValueError: No available memory for the cache blocks. Try increasing
`gpu_memory_utilization` when initializing the engine.
```

That is KV-cache admission, not a kernel failure: the 3.33 GB BF16 draft body plus the 0.262 GB `fc` and 0.254 GB selector codebooks leave no room for cache blocks at 0.95 utilization. The INT4 body is what makes the same arms start at 65,536 tokens. The closed arm is recorded as `DNR-048`.

## TensorFold Route A versus stock: paired quality diff

Same prompts, same seed, same session, 26 paired items; the two routes differ only in the draft-time attention path.

| Category | Stock | Route A | Broken | Fixed |
|---|---:|---:|---:|---:|
| code | 2/2 | 2/2 | 0 | 0 |
| exact | 3/5 | 3/5 | 0 | 0 |
| logprob | 0/4 | 0/4 | 0 | 0 |
| multiturn | 2/3 | **3/3** | 0 | 1 |
| tool | 11/12 | 11/12 | 0 | 0 |
| **Overall** | **18/26** | **19/26** | **0** | **1** |

Excluding the four logprob items, which neither arm answers, that is **19/22 against 18/22**. The single fixed ID is `multiturn.state.counter`; there are no broken IDs; the exact paired McNemar p is `1`.

Disclosed limitation: neither arm returns logprobs, so all four logprob probes are missing, zero logit positions were compared, and the harness verdict is `pass: false` on `missing_logprob_probes`. This is a task-level diff with verbatim outputs and no logit drift, which does not satisfy the logit-drift part of the quality gate on its own.

## Files in this bundle

- `drafter_depth_cells_sanitized.json` — every measured cell for all 12 arms (engaged and failed), per-arm launch ladder, acceptance, and per-depth medians.
- `drafter_exactness_sanitized.json` — the greedy drafted-versus-serial pairs and the greedy diagnostic rates.
- `drafter_build_receipts_sanitized.json` — reduced-head and DFlash2-body build receipts, byte counts, hashes, round-trip checks, and CPU probe ranges.
- `tensorfold_routeA_vs_stock_sanitized.md` and `.json` — the paired quality diff, including verbatim mismatch output and the per-item pass table.
- `wave9_tier2_timeline_sanitized.txt` — the tier-2 campaign timeline with every launch rung and return code.

## Source receipt digests

These SHA-256 values identify the unsanitized measurement receipts used to create this bundle. The unsanitized receipts remain private because they contain host-local paths and device identifiers.

| Source receipt | SHA-256 |
|---|---|
| `SUMMARY.md` | `c88a2209fe0b41ee1d830cd2201f50989339d8615edc153e334ea9bad11dcbfd` |
| `cells.jsonl` | `999942dd77f3074d04f3bcb658377a1d5cfe522de4df2e89d0f59750fcf72b52` |
| `screen_summary.json` | `d0ff62a96018a03a80f8a1e4b232cb0d211ad5730df17d478a6824ea8f6e6d63` |
| `champion.json` | `4ade5560d87a7fe9a7b158e8147b1b6bbfb4056555956312d6d1cd83b484bcd9` |
| `exactness_champion_vs_serial.json` | `4c9dabb5fad679a076b58e2cd5c8704232f051aa06947888ab250dced7ec4736` |
| `c_int4_BUILD.json` | `cdb76fb4d609e8ce4910529b3bd2d0f0dd1092c72fbd4afd6aa4c77af0880f0d` |
| `dflash2_hfg16_BUILD.json` | `5771b7ae91ebaeaf0954c8ff777af2584126a8967ff9fdcbd001cc73c87201a7` |
| `REPORT.md` | `f8c71ac64a1d55341f3dc78aa0ea060b7c7aec8837fb4c4b6f51f7bca229f780` |
| `tier2_gpu_run.log` | `68ca282b0253d6a4ef980d163435e63810a9717c09887b7fb3f3e9d3c04f5b13` |
| `diff_tf_routeA_vs_stock.json` | `8d18ae2d5331f96aa94a4024a01d29f4a7d492ee99cbb261c0c973a65f6610c3` |
| `diff_tf_routeA_vs_stock.md` | `766ca8deebc1e008744af2d3c80b3e0e10644477495e54441c424bec9a16682f` |
| `eval_tf_stock.json` | `49f7b610dcb704f10ac6ee3f8309646096b46dacfb4eb79d12678424644d91be` |
| `eval_tf_routeA.json` | `fc0ac96654827f141f9e9e226916dd0b3812d99ff1487559c4218ac8f27cefa3` |

## Claim boundary

These are one-host measurements on one Intel Arc Pro B70 at a 230 W cap, single stream, thinking-on model-card sampling, and the rates count reasoning tokens because every cell stops at the 512-token limit inside reasoning.

Not established here: finished-answer throughput, any task-quality claim for the drafted arms themselves, drafted-versus-serial equality above 32K, quality of the INT4 DFlash2 body beyond its CPU probes, any B60 or cross-hardware result, and any claim that the reduced head is free — it is lossy outside its 32,768 carried rows. The measured arms ran an unpublished plugin working tree; the equivalent changes are CPU-tested but not published as a tagged release, which is why this generation stays provisional.

## 2026-12-01 Closure Receipts (W10-D Verification)

Plugin generation note: these closure receipts did **not** run on the speed-cell tree (plugin 0.3.0 working tree + Wave-8 draft-head patch). Each item names its own build.

- **`cint4-mtp2` thinking-off paired quality diff (`cint4_mtp2_eval_diff_sanitized.json`), plugin `a8851b2` + Wave-8 patch mount:** Served with `--enable-auto-tool-choice --tool-call-parser qwen3_coder` and `enable_thinking=false` (matching the Wave-2 serial baseline): **`22/26` vs `22/26`** (`code 2/2`, `exact 3/5`, `logprob 4/4`, `multiturn 2/3`, `tool 11/12`), **`0` fixed, `0` broken, McNemar `p = 1.0`**, top-k KL surrogate mean **`4.27e-5`** (max `1.56e-4`).
- **`df2hfg-k3-c4` (`DFlash2-HFG16` K=3) greedy exactness (`df2hfg_k3_exactness_sanitized.json`), plugin `11c8f5b` (clean tree, parent of `a8851b2`) + Wave-8 patch:** **`lossy` (`0/2` exact)** vs serial at `0K` (first diff char `264`) and `8K` (first diff char `410`). Cause **unexplained**. Do not label `df2hfg-k3-c4` lossless.
- **Dual-B70 `TP=2` diagnostic (`tp2_dual_b70_diagnostic_sanitized.json`), plugin `a8851b2`:** With the cookbook dual-card `CCL_SYCL_*` thresholds, both TP ranks initialized via `xccl` and loaded `67/67` shards cleanly, then failed closed during memory profiling under `HF_INT4_G16_BACKEND=native` (`native backend has no W4A16 kernel for M=2048 > 8` on TP `RowParallelLinear`). No TP speed claim is published for `v0.4.0`; multi-card testing on `v0.4.0` targets independent DP replicas per card until TP `RowParallel` prefill support lands.
