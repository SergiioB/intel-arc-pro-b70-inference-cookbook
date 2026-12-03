# Gemma-4-26B-A4B-it on Intel Arc Pro B70

This directory is the family hub for Gemma-4-26B-A4B-it serving on one Intel Arc Pro B70 (32 GB, 230 W) via the out-of-tree [`vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu) plugin (`hf_int4_g16/2`) on stock `vllm/vllm-openai-xpu:v0.31.0`.

## Choose a route

| Route | Hardware | Artifact and serving goal | Start here |
|---|---|---|---|
| Candidate (2026-12-03 full measurement, release gate R6 partial: the other card was not empty): same `v0.5.0` route, `--kv-cache-dtype turboquant_k8v4` | One B70 (230 W) | Model-card sampled decode, interleaved with three BF16-KV boots: **78.54 / 75.08 / 64.81 tok/s** at 0 / 8K / 32K against **87.83-88.14 / 56.07-56.16 / 39.08-39.13**; TTFT at 32K 45.3 s against 182 s. Top-100 KLD against BF16 KV 0.024 nats per cached position, 0.014 of it from the attention backend. On two B70s (TP2 + expert parallel) `k8v4` misses the 1% KV gate on its CI (+0.63% [−0.05%, +1.33%], one boot per arm) | [Receipts](../../results/gemma4-26b-a4b/hf-int4-g16-v050-fullmeasure-20261203/SUMMARY.md), catalog records `gemma4-26b-a4b-vllm-hf-int4-g16-v050-k8v4-sampled-32k-20261203` and `gemma4-26b-a4b-vllm-hf-int4-g16-v050-k8v4-tp2-32k-20261203` |
| Candidate (2026-12-02, release gates R4 and R6 partial): vLLM XPU + `vllm-hf-int4-g16-xpu@v0.5.0`, same checkpoint, `--kv-cache-dtype turboquant_k8v4` with the plugin's Xe2 TurboQuant attention backend | One B70 (230 W) | Same checkpoint (`rev f216daa33b3b58263e8f168c53cbbcaf9755dc31`). Greedy decode **90.04 / 78.93 / 68.69 tok/s** at 0 / 8K / 32K against **92.19 / 58.57 / 40.58** with BF16 KV in the same session; **48.86 against 23.72 tok/s at 128K**; needle found at 262,016 tokens. Served PPL at cached positions **−0.33%** against BF16 KV (CI [−1.10%, +0.44%]). Holds fewer KV tokens than BF16 (`DNR-051`) | [Receipts](../../results/gemma4-26b-a4b/hf-int4-g16-v050-20261202/SUMMARY.md), catalog records `gemma4-26b-a4b-vllm-hf-int4-g16-v050-k8v4-32k-20261202` and `gemma4-26b-a4b-vllm-hf-int4-g16-v050-k8v4-128k-20261202` |
| **Current (2026-12-01):** vLLM XPU + `vllm-hf-int4-g16-xpu@v0.4.1`, HF-INT4-G16 v2 MoE Full-H GPTQ (`--chat-template` calibrated, `--kv-cache-dtype auto`) | One B70 (230 W) | Public bit-verified checkpoint [`SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) (`rev f216daa33b3b58263e8f168c53cbbcaf9755dc31`), 32,768 ctx, `--kv-cache-dtype auto`: **86.04 / 58.24 / 40.49 tok/s** decode at 0 / 8K / 32K, served-vs-offline PPL parity **PASS** (`0.74%` WT2 / `0.76%` Code), paired 26-item diff **17/26 -> 20/26** vs plain RTN (`3` fixed, `0` broken) | [Receipts](../../results/gemma4-26b-a4b/hf-int4-g16-v2-20261201/SUMMARY.md), catalog record `gemma4-26b-a4b-vllm-hf-int4-g16-v2-chatcal-auto-kv-32k-20261201` |
| Superseded (2026-11-30): BOS-less GPTQ staging + `fp8` KV | One B70 (230 W) | Historical first-MoE generation (BOS-less calibration + `fp8` KV; superseded by `2026-12-01` and `DNR-049`) | [Receipts](../../results/gemma4-26b-a4b/hf-int4-g16-moe-gptq-20261130/SUMMARY.md), catalog record `gemma4-26b-a4b-vllm-hf-int4-g16-moe-gptq-32k-20261130` |

## Measured shape to quote (2026-12-01, `v0.4.1`)

| Field | Value |
|---|---|
| Base model | `google/gemma-4-26B-A4B-it` revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Published artifact | [`SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) (`rev f216daa33b3b58263e8f168c53cbbcaf9755dc31`; `35,923/35,923` tensor payloads + `10/10` non-weight files bit-verified) |
| Engine & plugin | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` + [`vllm-hf-int4-g16-xpu@v0.4.1`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.4.1) (`970 passed, 1 skipped` GPU pytest) |
| Architecture | 30 layers (5 full-attention, 25 sliding), hidden 2,816, 128 experts at expert-intermediate 704 |
| Quantization | `hf_int4_g16/2`, `full_h_uncentered_gptq_v1`, `--chat-template` corpus (`eval_start_pos = 19`), `--min-expert-tokens auto` (`2,816`): 205 dense linears + 11,520 expert matrices (`602/3,840` cold experts on RTN, `0` stability-guard fallbacks) |
| Decode (`--kv-cache-dtype auto`, 256 out, n=3 medians) | **86.04 / 58.24 / 40.49 tok/s** at `0 / 8K / 32K` (`GPTQ_2` repeat: `86.02 / 58.24 / 40.56`; `RTN_ctrl`: `85.83 / 58.23 / 40.62`); TTFT `0.0689 / 11.91 / 152.30 s`; energy `2.04 / 11.81 / 112.45 J/tok` |
| Offline causal KL vs RTN W4A16 (`V2_GPTQ_AUTO`) | **−68.0% WT2** (`0.0460` vs `0.1438`), **−69.9% Code** (`0.0561` vs `0.1863`), **−66.7% OOD chat** (`0.4512` vs `1.3569`); paired 95% block-bootstrap CIs exclude zero (`P(A < B) = 1.000`) on all three |
| Served vs offline PPL parity (`tol = 1.0%`) | **PASS** across both fresh boots (`GPTQ_1` & `GPTQ_2`): WT2 `24.7174` vs `24.9014` (`0.739%`), Code `12.2540` vs `12.1614` (`0.761%`) |
| Deterministic 26-item battery (greedy, seed 4242) | **20/26** (`GPTQ_1` and `GPTQ_2` identical: `0` fixed, `0` broken) vs same-session plain RTN **17/26** (**`3` fixed, `0` broken**: `exact.string.transform`, `tool.email.arrays_and_body`, `tool.refusal.no_applicable_tool`) |

## Quick serve (`v0.5.0` candidate, `--kv-cache-dtype turboquant_k8v4`)

```bash
pip install --no-deps git+https://github.com/SergiioB/vllm-hf-int4-g16-xpu@v0.5.0
HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto vllm serve SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ \
  --max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype turboquant_k8v4 --trust-remote-code \
  --enable-auto-tool-choice --tool-call-parser gemma4
```

After upgrading from `0.4.x`, clear the vLLM compile cache once (`VLLM_CACHE_ROOT`, default `~/.cache/vllm`), see `DNR-050`. Use `--kv-cache-dtype auto` instead when you need the most KV tokens rather than speed at depth (447,574 against 278,859 at a 262K maximum).

## What changed on 2026-12-03 (`v0.5.0`, full measurement, candidate)

R4 now passes on one card and R6 is partial only because an unrelated, idle vLLM server stayed on the other card ([gate record](../../results/gemma4-26b-a4b/hf-int4-g16-v050-fullmeasure-20261203/README.md)).

- **Model-card sampled rates, interleaved `BF16 -> k8v4 -> BF16 -> 4bit_nc -> BF16`, with telemetry.** `k8v4` decodes 64.81 tok/s at 32K against 39.08 to 39.13 for the three BF16-KV boots (1.66×), and 11% slower at depth 0. The card stays below the 230 W cap at about 2.7 GHz in every arm.
- **Mean and tail KLD against BF16 KV.** 0.0236 nats per cached position for `k8v4` (p99.9 4.07) and 0.0210 for `4bit_nc`. Both show 0.0143 at positions that never read the cache, so most of the drift is the attention backend, not the KV format; the tail sits at chat-segment starts of the test rows.
- **Two B70s.** TP2 with expert parallelism serves and halves 32K prefill time with BF16 KV (361 against 178 tok/s), but adds only 3% to 14% to single-request decode. `k8v4` under TP2 misses the 1% PPL gate on its CI; use one card for `k8v4` until a repeat pair says otherwise.

## What changed on 2026-12-02 (`v0.5.0`, candidate)

This generation is a candidate: release gates R4 (no mean and tail KLD) and R6 (no per-cell telemetry, greedy rates, no interleaved session) are partial. See the [gate record](../../results/gemma4-26b-a4b/hf-int4-g16-v050-20261202/README.md).


- **`turboquant_k8v4` is faster at depth.** The plugin's Xe2 TurboQuant backend decodes with XMX: 68.69 against 40.58 tok/s at 32K (1.69×) and 48.86 against 23.72 at 128K (2.06×), greedy, same session. TTFT at 32K falls from 181.5 s to 44.9 s because the plugin backend replaces vLLM's `TRITON_ATTN` prefill for this model.
- **Served PPL at cached positions stays inside the CI of BF16 KV** (battery: 2 items broken on `k8v4`; mean and tail KLD not measured). Served PPL on positions that read K/V back from the cache: −0.33% against BF16 KV (CI [−1.10%, +0.44%]). Rotating V (default) moves it by −1.09% against unrotated `k8v4`.
- **Not a capacity route on Gemma-4 (`DNR-051`).** vLLM keeps the first two and last two layers at BF16 under TurboQuant, and the total ends below BF16.
- **Digit-DPAS MoE prefill is on by default:** TTFT at 8K 12.03 s against 14.16 s, decode unchanged.
- **Separate compile caches per A/B arm (`DNR-050`).** A shared cache replayed the first arm's `HF_INT4_G16_MODE`; v0.5.0 reads the mode at call time.

## Quick serve (`v0.4.1`, `--kv-cache-dtype auto`)

```bash
pip install --no-deps git+https://github.com/SergiioB/vllm-hf-int4-g16-xpu@v0.4.1
HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto vllm serve SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ \
  --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype auto --trust-remote-code \
  --enable-auto-tool-choice --tool-call-parser gemma4
```

## What changed on 2026-12-01

- **Serve with `--kv-cache-dtype auto`, not `fp8` (`DNR-049`).** A same-session A/B ([receipt](../../results/gemma4-26b-a4b/kv-dtype-ab-20261201/SUMMARY.md)) and the interleaved `v0.4.1` depth ladder confirm `auto` KV lifts decode from `78.49 / 24.18 / 10.90` to **`86.04 / 58.24 / 40.49 tok/s`** (`2.41×` at 8K, `3.71×` at 32K) and cuts 32K request energy by `44%` (`202.2 -> 112.45 J/tok`).
- **Root-caused and fixed the 2026-11-30 BOS-less corpus and served-PPL parity failure (`v0.4.1`).** Instruction-tuned `google/gemma-4-26B-A4B-it` is off-distribution on raw prose/code even with `<bos>` (BF16 WT2 PPL `29,406.8`), and offline `V2_GPTQ_W4A8` quantized routed experts to W4A8 whereas live `HF_INT4_G16_MODE=auto` runs dense W4A8 + experts W4A16. Plugin `v0.4.1` adds `--chat-template` (`eval_start_pos = 19`, bringing BF16 WT2 PPL to `25.49` and Code to `12.17`) and the `V2_GPTQ_AUTO` parity arm, closing the served-vs-offline PPL gate (`0.74%` WT2, `0.76%` Code) and delivering a clean `+3` (`17/26 -> 20/26`, `0` broken) paired win over same-session plain RTN.

## Do not mix

- The `2026-12-03` model-card sampled rates with the `2026-12-02` greedy rates, or the `2026-12-03` TP2 greedy filler-prompt rates with either.
- The `2026-12-02` greedy rates (`exactness-only`) with the `2026-12-01` model-card sampling rates: greedy runs faster at `0K` (`92.19` against `86.04 tok/s` with BF16 KV).
- The `0K` decode rate (`86.04 tok/s`) with deep-context rates (`58.24` at `8K`, `40.49` at `32K`, where `32K` TTFT is `152.3 s`).
- The superseded `2026-11-30` BOS-less / `fp8` KV numbers with the `2026-12-01` `v0.4.1` / `auto` KV numbers.
- This MoE route with dense Qwen3.8-27B or Nanbeige4.3-33B routes.
- The `20/26` greedy battery with a clean quality pass: `6/26` items (five `tool.*` items and `exact.arith.sumsq384`) still miss, and no same-session BF16 26-item run was executed on a single 32 GB card.

## Claim boundary

`v0.5.0` full measurement (2026-12-03): one B70 for the sampled rates and KLD, to 32K, C1; two B70s with TP2 + expert parallelism for PPL and greedy comparisons only, one boot per arm.

`v0.5.0` (2026-12-02): one B70, `--tensor-parallel-size 1`, greedy rates, `turboquant_k8v4` and `turboquant_4bit_nc` measured to 32K (`n=3`), `k8v4` at 128K and 262,016 (`n=1`). Multi-card serving is not part of this record.

`v0.4.1` (2026-12-01): one host, one Intel Arc Pro B70 (32 GB, 230 W), single stream, `--tensor-parallel-size 1` (MoE TP > 1 is refused by the plugin), `--kv-cache-dtype auto`, up to 32,768 context. No B60, multi-card, or >32K claim is made. The route stays `provisional` pending independent reproduction and because `6/26` greedy battery items still fail.

## Related authorities

- Measurement and release gates: [BENCHMARK-FORMAT.md](../BENCHMARK-FORMAT.md)
- Image and patch compatibility: [IMAGE-AND-PATCH-MATRIX.md](../IMAGE-AND-PATCH-MATRIX.md)
- Closed arms (`DNR-049`, `DNR-050`, `DNR-051`): [DO-NOT-REPEAT.md](../DO-NOT-REPEAT.md)
- Generated numeric view: [BENCHMARK-CATALOG.md](../BENCHMARK-CATALOG.md)
