# Changelog

## Unreleased

- Issue triage: stop labelling from maintainer replies and from issue-form headings. A reply saying "only acts on TP2 or PP2" kept re-adding `pp:2` to the TP4 report #38, and the bug form's "Logs / dmesg / coredump" heading tagged every bug report `driver-hang` (#15). Re-classifying all 60 issues changes only #38, #15 and #8, each by dropping a false label.
- Windows Docker kit: update the SHA-256 pins for `patch_draft_lmhead_int4.py` and `patch_draft_mtp_int4.py`. The TP guard commit `d9c95e5` changed both files but not the pins, so `Build-Qwen38Image-Docker.ps1` stopped with a hash mismatch (#15).
- Windows Docker and WSLC kits: add `patch_xpu_only_platform.py`. On hosts that also have an NVIDIA GPU, WSL exposes NVML in the container and vLLM stopped with `Only one platform plugin can be activated, but got: ['cuda', 'xpu']` (#15). Rebuild with `Upgrade-Qwen38-Docker.ps1`.
- `patch_vllm_worker_affinity.py`: make the `xpu_worker.py` device-remap hunk idempotent. Its marker never matched the injected text, so a second run in the same container (any restart) failed with `anchor count 0 != 1` and the startup chain exited. Checked on the `f01e24f6` image trees with the #38 order (affinity, accepted-sync, eagle-drop, backward-copy) applied twice: all exit 0, 3/3 backward-copy guards (#38).
- Qwen3.8-27B SC5: measure int8 vs fp16 prefill as served. int8 shifts the held-out chat distribution by KL 0.00099, about 70 % of SC5's weight KL to BF16. fp16 prefill reads cold prompts 1.63×/1.54×/1.34×/1.28× slower at 8K/32K/131K/190K. Document the opt-in `--prefill fp16` mode (b70-launcher 0.6.10) and the `--set env.EXL3_INT8_PREFILL=0` serve flag.
- Put measured wins, failed routes, unpublished lab screens, and ranked stop/go decisions in `docs/WHAT-WORKED.md`; shorten the README chooser to one entry per goal.
- Qualify historical MoE and TP2 headlines, distinguish the quick-start BF16 drafter from the draft-INT4 result, and add required tool-call parser flags to `START.md`.
- Close the own-corpus shortlist as an invalid thermal screen without a speed claim; point readers to the already verified draft-INT4 result instead of scheduling a duplicate A/B.
- Qwen3.8-27B SC5: publish the KL screen vs BF16 (SC5 KL 0.418×/0.161× of plain 4.00bpw), the SC_5.00bpw_H6_V6 check (text-identical, does not load), and pin `exl3xpu-mixedk:20261014` (same layers as `20261013`; source: [SergiioB/exl3xpu-mixedk](https://github.com/SergiioB/exl3xpu-mixedk); prior `20261012c` behaves the same) with the one-command launcher path.

## [1.29.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.28.0...v1.29.0) (2026-12-03)


### Features

* **bench:** --sampling sets model-card values the generation config lacks ([fc7dd8e](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/fc7dd8ed27d0239a6be371556c3edec12d2adddf))
* **bench:** v0.5.0 full-measure steps (top-k KLD, sampled ladder, long QA, sysfs telemetry) and mixed-prefill repro ([5eefa5b](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/5eefa5bc1358cacffc04d0046980ec58288629d9))
* **bench:** v0.5.0 full-measure tools: top-k KLD, sampled ladder, long QA, sysfs telemetry, mixed-prefill repro ([abd94b2](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/abd94b24d2cbc536dec8296acfacccbebcfac2f2))


### Bug Fixes

* **bench:** KL lower bound widens the residual by the logprob rounding instead of a 1e-12 floor ([9b47b9e](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/9b47b9e17b4461811e175123316376722bcdefe7))
* **bench:** ladder_sampled refuses to run without card sampling values ([311f744](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/311f74415d060cf1bad249f0ddbc9e0e20b58e78))
* **bench:** long QA answer budget 128 tokens so two-hop answers are not cut ([c2e2d44](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/c2e2d4411a750655d33122c4c8fb7c5a831cc285))
* **bench:** long QA through the chat template with thinking off; add telemetry summary ([12dbfe5](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/12dbfe5b35c61bd08c0c080b432ca9f249001f78))
* **bench:** mixed-prefill repro imports vLLM only inside the container (stdlib-only check) ([9d00ed6](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/9d00ed6cee845a5cf188cbb697e4a726dfc9f5a7))
* **release:** a cancelled ci run leaves the release PR open; document the tag recovery ([a33e27c](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/a33e27c484a58cd5878843831a97d4211e56fde2))
* **release:** the release job merges its own PR after ci passes and dispatches itself to tag ([4480a16](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/4480a168beda2879354c9c0a90e58716892fad0f))
* **release:** the release job merges its own PR after ci passes and dispatches itself to tag ([b4a291e](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/b4a291e3fcb98023fccb7477cc63bacb0a13c9ec))

## [1.28.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.27.0...v1.28.0) (2026-12-03)


### Features

* **benchmarks:** add live KV-arm harness, paired served-PPL script and greedy no-think battery ([c977960](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/c9779600ba2ec3c2faed0562b1d6bbf234c26761))


### Bug Fixes

* **benchmarks:** fail closed on bad inputs in the KV-arm harness and paired PPL ([bbece16](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/bbece16081c47c97f121b64993224c523b131629))
* **benchmarks:** fail when the plugin path is not a git tree; print usage in paired PPL ([cc78876](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/cc78876f212d7d32bcdd96fa4b5bd34e42c8ddcd))
* **benchmarks:** record position identity in paired PPL and parse every TP flag form ([f8fc113](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/f8fc1131f6f9ff4fbc305f2303065e738ae4cedc))
* **benchmarks:** refuse a two-card arm without four device nodes and TP 2 ([0c1b6a8](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/0c1b6a8cc7ea6fc994e6ee931bbce0300a179178))
* **benchmarks:** require = or a space after --tensor-parallel-size in the KV-arm harness ([032f8f1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/032f8f19cd6fa0cd1603cdac0c6a1c64b3f7c96a))

## [1.27.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.26.0...v1.27.0) (2026-12-01)


### Features

* **gemma4-26b-a4b:** add v0.4.1 chat-template GPTQ + auto KV benchmark record ([27a64be](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/27a64be3021330cc02d2787c3dddb4d3c660cfaa))
* **gemma4-26b-a4b:** publish HF-INT4-G16 v0.4.1 chat-template GPTQ + auto KV receipts and HF checkpoint ([7d9cbfa](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/7d9cbfa3c6b4d300bd676bc4eca4835523f1b966))

## [1.26.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.25.0...v1.26.0) (2026-12-01)


### Features

* **catalog:** record the 2026-11-30 drafter and Gemma-4 MoE generations ([d0a07f3](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/d0a07f32e13a1bb56a13a477a1ec841247926b06))
* **inkling2-mini:** add verified Caveling 2 Mini drop-in route and Nanbeige HF artifact ([279c602](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/279c6026f207241cadfe727cf50462a0cc233647))
* **results:** add 2026-11-30 drafter and Gemma-4 MoE receipt bundles ([0b80e98](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/0b80e9884bdeb878cca8407bfb64d8a865a3b611))

## [1.25.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.24.1...v1.25.0) (2026-11-30)


### Features

* **gates:** machine-check release gates R1-R8 ([11c272d](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/11c272df97ad2443acb183f17aea5733527df24c))
* **governance,eval:** R1-R8 release gates, public eval-diff tools, Qwen3.8-27B & Nanbeige4.3-33B HF-INT4-G16 v2 receipts ([16bb3dd](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/16bb3ddf51452efcc890895f4d0ec7d3a4a5624e))
* **tools:** package eval-diff and checkpoint verifier as public tools ([e830d4a](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/e830d4abc7e281a0931b7c4e48b2b46c2c139f39))


### Bug Fixes

* **ci:** skip PR bot comments on fork pull requests ([7470e75](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/7470e75cc4c62709174faaa4690d4b163194442a))
* **ci:** skip PR bot comments on fork pull requests ([918eeb3](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/918eeb393fb78bf39edbe957be390ad1b0aeb5e5))
* **eval-diff:** harden grading and checkpoint verification ([4bdb1bc](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/4bdb1bca56c4a576e46e5ec9d25408898c8ef401))
* **release:** resume release-please from the hand-cut v1.24.1 ([b07d14a](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/b07d14a9688e2ae70a9485ffd0c390a3f4b06516))
* **release:** resume release-please from the hand-cut v1.24.1 ([d206145](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/d20614592d77f0583c3adb5034453ea2de5f141f))
* **release:** run release-please one run at a time ([9811d41](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/9811d418770ed49860277f1804bc922f08bd1252))
* **release:** run release-please one run at a time ([0d59158](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/0d59158f249381c11f712d11db5d5d14d0f08163))

## [1.24.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.24.0...v1.24.1) (2026-11-26)

Unified release on `master` merging PR #116 (V11 12-family study, 6 charts, 47 receipts) and PR #117 (`Exp 21` quiet-host Gemma-4, `Exp 22` `8K -> 128K` live turn-latency scaling, and Section 11.10 single-author validation scope = **49 sanitized receipts total**), with the final brighter, faster narrated explainer videos attached below.

##### Added in `v1.24.1` (over `v1.24.0`)
- **`Exp 21` (Section 11.8):** Quiet-host live multimodal `Gemma-4-26B-A4B-it` (`84.76 / 70.80 / 55.60 tok/s`, `8/8` canaries, vision PASS, live vs offline WT2 PPL `25.983` vs `25.982`) and direct served-kernel 4-check gate on `--cal-chat-template` (WT2 `-20.3%` PASS, OOD chat `-22.9%` PASS, `-b` PASS, Code `-12.5%` CI upper `+0.00073` FAIL -> kept `publishable: false`).
- **`Exp 22` (Section 11.9):** Quiet-host live `vllm serve` (`v0.31.0`, `FP8` KV, `24` interleaved runs, `6/6` hidden-needle checks at `64K` & `128K`) showing `HF-INT4-G16-BC` wins full cold turns in wall clock and card energy at `32K` (`+2.25 s`, `-7.0%` J), `64K` (`+4.51 s`, `-6.7%` J), and `128K` (`+5.36 s`, `-3.0%` J) up to `~791–1,455` output tokens despite `-10%` decode, while documenting prefill-ratio narrowing at `128K` (`+25% -> +4.2%`) and the warm prefix-cache caveat.
- **Section 11.10:** Explicit single-author lab validation scope (distinguishing internal AI audits from independent external human peer review).

##### Unified Ecosystem Links
- Technical report V11 (`master`): https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/qwen38-27b/quantization-study-v11-202611/README.md
- `vllm-hf-int4-g16-xpu v0.2.1`: https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.2.1
- `intel-xpu-inference-optimisation-skill v3.9.0`: https://github.com/SergiioB/intel-xpu-inference-optimisation-skill/releases/tag/v3.9.0
- Hugging Face sidecars: https://huggingface.co/SergiioB/biascorr-sidecars-v1
- Hugging Face `Qwen3.8-27B-HF-INT4-G16-BC`: https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-BC

## [1.24.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.23.0...v1.24.0) (2026-11-26)

Publishes the full Opus-5.5-signed-off **Quantization Deep Study V11** (`docs/qwen38-27b/quantization-study-v11-202611/README.md`), 6 verified `1600x900` PNG charts, 47 sanitized receipts (`results/qwen38-27b/quantization-study-v11-202611/`), and both continuous kinetic explainer animations attached below.

##### Headline Results (All Receipt-Backed)
- **12-family data-free sweep:** `HF-INT4-G16` beats `MLX-4bit` (`12/12`) and `SymINT4-G128 RTN` (`11/11`, plus shipped GPTQ on `Qwen3.8-27B`); `V > K` weight sensitivity holds in `11/12` architectures.
- **MoE & `vllm-hf-int4-g16-xpu v0.2.0`** (https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.2.0): uniform `Had64` (`hf_int4_g16/2`), `2.0–2.54 MiB` `shared-only` MoE sidecars passing 3-check and 4-check OOD chat gates on `Gemma-4-26B-A4B-it` and `Qwen3.6-35B-A3B` (`-36.7% / -22.2% / -29.4%`), quiet-host grouped prefill (`3.41x–3.52x` Gemma / `3.27x–3.46x` Qwen at `M=512`), and live multimodal `Gemma-4-26B` `vllm serve` (`14.68 GiB`, `8/8` canaries, vision PASS, `83.2 tok/s` C=1 decode on a non-quiet host, `25.16` live vs `25.19` offline PPL; note raw-cal sidecar held back).
- **Ultra-low-bit & 2-bit task rescue (`Exp 18` & `Exp 20`):** On `Qwen3.8-27B` `2.26 bpw` (`had_int2_g16`), a single `14.9 MiB` open-loop `BiasCorr` vector rescued 160-item graded tasks from **`31 -> 93/160` (`72/10`, `p = 1.0e-12`)**, GSM8K **`8 -> 50/60` (`42/0`, `p = 4.5e-13`)**, untruncated GSM8K `6 -> 15/17` (`p = 0.0039`), and WT2 PPL `65.2 -> 20.3`. At 3-bit (`1,024`-token cap), uncorrected already scores `58/60` vs `57/60` (`p = 1.0`), exposing the earlier 384-cap artifact. Simple open-loop `BC_open` beat closed-loop `BC_closed` in `6/6` formats.
- **KV cache & `Ternary-Bonsai-2-27B` (`Exp 19A/B`):** Plain Hadamard-rotated `K3V4/K3V3` beats TurboQuant 1-bit QJL by **`~3.1x / 2.65x`** lower KL and stacks cleanly on `HF-G16 + BC` (`256K` context projected in `20.0–20.5 GiB` on 1x B70). PrismML's `Ternary-Bonsai-2-27B` (`0.653` all3 KL) beats PTQ 2-bit/ternary, trails PTQ INT3+BC (`0.271`), and rejects every `BiasCorr` variant.
- **Spanish zero-shot, 4K context, & quiet-host Gate 5 (`Exp 20` & `Gate 5`):** Both `v1` sidecars pass modern Spanish Wikipedia (`-17.1% / -19.0%` KL) and Don Quixote (`-12.7% / -22.6%`), continue helping at `2,048` and `4,096` tokens, and on quiet-host TensorFold patch v5 (`230 W / 2,800 MHz`, `<= 55 C`, `n=3`) add `<= +0.30%` TTFT (`0` to `128K`) with `11/11` `drafted == serial` on both GPU0 and `--tp 2`.

##### Links
- Technical report V11: https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/qwen38-27b/quantization-study-v11-202611/README.md
- `vllm-hf-int4-g16-xpu v0.2.0`: https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.2.0
- KL-gated sidecars on Hugging Face: https://huggingface.co/SergiioB/biascorr-sidecars-v1
- `Qwen3.8-27B-HF-INT4-G16-BC`: https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-BC

## [1.23.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.22.0...v1.23.0) (2026-11-25)

Adds the V10 quantization study, developer/agent playbook, KL-gated BiasCorr exporter, both 1600x900 result cards, and 30 sanitized receipts under `docs/qwen38-27b/quantization-study-202611/`.

##### Highlights (Measured on Intel Arc Pro B70, 230 W)
- **Live-gated 15 MiB BiasCorr sidecars** (https://huggingface.co/SergiioB/biascorr-sidecars-v1): cuts 64-layer causal KL vs BF16 by `-23.9%` prose / `-14.2%` code on shipped `Qwen3.8-27B-MLX-4bit` (`f5fce21b...`) and `-15.3%` / `-13.5%` on `HF-INT4-G16` (`afafdc60...`), with `<= +0.41%` TTFT (0 to 128K, predecessor sidecar) and `drafted == serial` exactness in patched TensorFold (https://github.com/ashhart/TensorFold/pull/5028).
- **Trellis vs scalar (`TFQ3-4b` vs `HF-INT4-G16`):** Across 400 common decoder matrices, `TFQ3-4b` (`4.001 bpw`) beats scalar G16 (`4.260 bpw`); isolating `TFQ3`'s packed `lm_head` shows `+0.00679` WT2 KL and `-4.45 pp` Top-1 cost; offline `TFQ3` matched-400 + BiasCorr lowers WT2 KL `-26.7%` and Code KL `-19.6%`.
- **Live `vLLM-XPU` plugin** (https://github.com/SergiioB/vllm-hf-int4-g16-xpu): XPU graphs ON, `1.28x` faster 8K prefill (`2,364` vs `1,849 tok/s`), `1.26x` faster 32K prefill (`2,054` vs `1,634 tok/s`, `-10.7%` J/tok), `-57.3%` W4A16 / `-55.4%` W4A8 code KL, and `287/329` vs `283/329` (`p = 0.48`) against shipped `GPTQ-Int4-sym-G128` (honest trade-off: `C=1` decode is `10%` to `12%` slower).
- **7-family reproduction (`Exp 13B`, `Exp 15B`):** `HF-INT4-G16` data-free beat `MLX-asym-G64` and `SymINT4-G128` on KL across all 7 tested architectures, while open-loop `BiasCorr` regressed calibrated GPTQ (`+5.7%` WT2) and 4 smaller/Post-Norm families (`SmolLM2-1.7B`, `Llama-3.2-3B`, `Phi-4-mini`, `OLMo-2-7B`), motivating the mandatory 3-check KL gate.

##### Links
- Technical report: https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/qwen38-27b/quantization-study-202611/README.md
- KL-gated sidecars: https://huggingface.co/SergiioB/biascorr-sidecars-v1
- `Qwen3.8-27B-HF-INT4-G16-BC`: https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-BC
- `vllm-hf-int4-g16-xpu` plugin: https://github.com/SergiioB/vllm-hf-int4-g16-xpu
- Upstream TensorFold PR: https://github.com/ashhart/TensorFold/pull/5028

## [1.22.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.21.0...v1.22.0) (2026-11-24)

#### Highlights
Adds opt-in **Exact-Tail Single-Slot Ring Prefix Caching (`INK2_RING_PREFIX_CACHE=1`, Apply 6; default `0` = `--no-enable-prefix-caching` exact stock)** for **Inkling 2 Mini** on one 32 GB Intel Arc Pro B70 (`Vision ON + FP8 E4M3 KV + CUTLASS Xe2 + DSpark k=7 + hybrid SDPA + ESIMD decode`, `FULL_DECODE_ONLY`):

- **Root-cause alignment fix (`19% -> ~100%` hit coverage):** Hybrid conv/SWA/full-attn KV groups align prefix hits to `cache_hit_alignment_tokens = LCM(16, 128, 64) = 128`; sizing `slack = max(32, hit_tokens + 8) = 136` covers every prompt length & growing multi-turn boundary.
- **Measured Warm TTFT across previously-vetoed `mod 128 = 44..68` lengths:**
  - `18K`: **`5.21–5.35 s -> 0.05 s`** exact resend (`~99x`, bit-identical SHA-256) · **`0.18–0.23 s`** `+new-turn` hit
  - `75K`: **`25.4 s -> 0.14 s`** exact resend (`~189x`, bit-identical SHA-256) · **`0.33 s`** `+new-turn` hit
  - `128K`: **`49.5–49.6 s -> 0.21–0.22 s`** exact resend (`~227x`, bit-identical SHA-256) · **`0.47 s`** `+new-turn` hit
- **5-turn growing coding/retrieval session @ `75K`:** every turn hit `cached=75,008` in **`0.35–0.38 s` TTFT**, and Turn 4 recalled needles from both Turn 0 and Turn 2.
- **Control proof:** Flag-off stock `--enable-prefix-caching` diverged on exact resends at token 12–72 (`vllm#53912` class, with and without DSpark); `INK2_RING_PREFIX_CACHE=1` eliminates resend corruption by construction and isolates `cache_salt` cleanly (`cached=0`).

- Full PR: https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/pull/112
- Apply notes & installer: `patches/inkling2-mini-vllm-xpu/APPLY.md` (Apply 6) & `install-ring-prefix-cache.sh`

## [1.21.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.20.0...v1.21.0) (2026-11-23)

#### Highlights
Adds two independently opt-in (`default 0` = byte-identical stock Triton) Intel Xe2 (`bmg_g31`) accelerators for official native `NVFP4/MXFP8` **Inkling 2 Mini** on one 32 GB Intel Arc Pro B70 (`Vision ON + FP8 E4M3 KV + DSpark k=7`, `ctx=262144`, `FULL_DECODE_ONLY` XPU graph replay):

1. **`INK2_HYBRID_PREFIX_SDPA=1` (Chunked `<= 8K` oneDNN Prefix SDPA + Triton Relative-Bias Tail, persistent 16 MiB scratch):**
   - Cold prefill: **`2,706 -> 3,048 tok/s` (+12.6% @ 64K)** · **`2,149 -> 2,575 tok/s` (+19.9% @ 128K)** · **`1,586 -> 2,023 tok/s` (+27.6% @ 245K)**
2. **`INK2_ESIMD_DECODE_ATTN=1` (AOT `bmg_g31` ESIMD XMX `PagedXmx<M>` Decode Attention, `SWA=16`, `FULL=128`, 24/24 parity `rel_l2 <= 2.63e-3`):**
   - Live decode (`e0.9`): **`54.1 -> 68.0 tok/s` (+12% step/s @ 64K)** · **`59.6 -> 76.1 tok/s` (+19% step/s @ 128K)** · **`37.6 -> 56.6 tok/s` (+33% step/s @ 245K)**
   - Decode energy: **`-22%` @ 128K** (`3.85 -> 3.01 J/tok`), **`-27%` to `-34%` @ 245K** (`6.12 -> 4.06 J/tok`)
3. **Closed Arms Documented:** `DNR-046` (BF16 SWA ring `M=8` launch-bound `1.94 vs 1.95 ms`) and `DNR-047` (one-shot `>32K` oneDNN SDPA superlinear regression `0.70x / 0.46x`).

- Full PR: https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/pull/111
- Recipe & apply instructions: `docs/inkling2-mini/INKLING2-MINI-VLLM-XPU.md`, `patches/inkling2-mini-vllm-xpu/APPLY.md`

## [1.20.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.19.0...v1.20.0) (2026-11-23)

Closes all three open Hy4-Flash confirmations (PR #110, 96 catalog records, 12/12 gates PASS): (1) HY4S_VRAM_STATIC=1 makes serial greedy 100% bit-deterministic and proves --draft dfly2 is 100% lossless (drafted == serial 3/3 exact SHA-256); (2) --max-context 262144 --kv-host-above 262144 (3.78 GB all-VRAM KV) lifts 245K prefill from 98 to 665.3 tok/s with exact 245,752-tok needle PASS on both serial and dfly2; (3) gating Q().wait() on any_p2p verified speed-neutral (retained as ordering cleanup), 6/6 clean sessions, +0 GPU dmesg faults.

## [1.19.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.18.0...v1.19.0) (2026-11-23)

Adds the complete dual-B70 Hy4-Flash family slice (PR #109, 95 catalog records, 88 docs, 12/12 gates PASS): patched Strata v0.2.20 (strata-hy4-b70-opt.patch), 0K-124K all-VRAM speed ladder (702.7-737.8 tok/s cold prefill = 2.99x stock, 17.0-20.2 serial / 38.3-39.7 tok/s opt-in dfly2), localized 1M max loadable context / 128K full-speed all-VRAM context, 5/5 gate + 125,999-tok exact needle PASS, 3-panel 2x PNG dashboard, optimization thought process, closed arms DNR-043..045, and ranked remaining levers.

## [1.18.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.17.0...v1.18.0) (2026-11-23)

#### Highlights (PRs #104, #105, #106, #108)

- **Opt-In AOT `bmg_g31` SYCL `M=1` Decode Attention (`INK2_SYCL_DECODE_ATTN=1`, PR #106):**
  - Zero-external-dependency SYCL `SingleTokSplitKernel` (`patches/inkling2-mini-vllm-xpu/build-sycl-decode-attn-xe2.sh`) cuts isolated `M=1` `256K` FP8 decode attention **4.76×** (`50.24 ms -> 10.56 ms`, `78%` sustained GDDR6 BW, `rel_l2 = 2.58e-3`).
  - Live same-binary controlled A/B under `FULL_DECODE_ONLY` XPU graph replay (`512K` FP8 KV, `230 W`): **`+19.8%` @ 64K** (`37.50 -> 44.94`), **`+39.3%` @ 128K** (`28.90 -> 40.25`), **`+71.0%` @ 256K** (`20.07 -> 34.32 tok/s`), `4/4` quality + `128K` exact retrieval PASS. Hybrid dispatch preserves Triton XMX DPAS on `M>=2`.
- **Clean-Tree CUTLASS Xe2 Build & Opt-In Patch Fix + Independent Parity Proof (PR #108, thanks `@mgaruccio`!):**
  - Fixes missing include paths (`vllm-xpu-kernels` root, `sycl-tla/tools/util/include`), `-Xspirv-translator -spirv-ext=...` for `icpx 2026.1.1`, `-DTORCH_EXTENSION_NAME`, `ocloc` check, and regenerated patch hunk against `vllm-inkling2-xpu@2e9d28b`.
  - Records independent 4,174-position teacher-forced CPU FP32 parity check (`0.9935` CUTLASS vs `0.9933` Triton vs `0.9938` CPU BF16 floor) and bit-identical greedy determinism across runs.
- **Full `2K -> 496K` Dashboard PNG, Section G Bottleneck/Speculative Roadmap & Playbook Mindset (PRs #104, #105):**
  - Refreshed 3-panel `b70-inkling2-mini-vllm-xpu-context-20261122.png` through `496K` (`+0.07%` PPL @ 245K, `3.58` @ 496K, `2/2` exact dual-needle recall @ `495,964` tok).
  - Documented exact `M=8` verify millisecond budget, ranked next levers, speculative-decoding improvements, and closed Split-KV / Adaptive-DSpark arms.
- **Catalog & Validation:** `94` records current, `86` docs corpus current, all `12/12` `scripts/check-repo.py` gates PASS.

## [1.17.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.16.0...v1.17.0) (2026-11-22)


### Features

* **inkling2-mini:** 4K-496K FP8 KV perplexity stability (+0.07% @ 245K) & 496K dual-needle recall + Chunked-LSE prefill ([9b3bb1c](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/9b3bb1c8af0671090ebf98ab0d5fafee1a07322d))
* **inkling2-mini:** add 4K-496K FP8 KV perplexity & dual-needle proof plus Chunked-LSE 512K prefill ([3b1547b](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/3b1547b9cd0f99b6fd8a43cd85adc3d52630b6c8))

## [1.16.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.15.0...v1.16.0) (2026-11-22)


### Features

* **inkling2-mini:** add opt-in XPU Vision Tower (23-layer ViT) and FP8 E4M3 KV cache (up to 512K KV) ([0ceaf3f](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/0ceaf3fb9dd30753abad84e42e2ce9f9873e6426))
* **inkling2-mini:** opt-in XPU Vision Tower (23-layer ViT) & FP8 E4M3 KV cache (up to 512K KV) ([b699f7a](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/b699f7abdc27daef4cbac7ffb09952f72fd4d563))

## [1.15.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.14.0...v1.15.0) (2026-11-22)


### Features

* **control-plane:** wire optimise intent and standalone Intel XPU optimisation skill ([79b6032](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/79b6032ff1c0abd8dd1ec5ce7b7324b59966e217))
* **skills:** add Intel XPU inference optimisation skill and wire optimise intent across cookbook ([37462b0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/37462b0622143a51880b7291a03237914971ac6a))

## [1.14.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.13.1...v1.14.0) (2026-11-22)


### Features

* **inkling2-mini:** add opt-in CUTLASS Xe2 NVFP4 kernel, DSpark 0-104K & 160K/256K evidence, and context charts ([b447a98](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/b447a98171c2bb6a74791eea34dfbc3c7e6d9b00))

## [1.13.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.13.0...v1.13.1) (2026-11-17)


### Bug Fixes

* **catalog:** make every benchmark evidence link resolve ([#85](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/85)) ([21cd5a0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/21cd5a06908047641a0788e818d2401cd639814a))


## [1.13.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.12.1...v1.13.0) (2026-11-10)


### Features

* Qwen3.8-27B first run is EXL3 + MTP3 at model-card sampling ([abf7b2a](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/abf7b2a94f44ebb1da1ee0bd4569893afbca4120))
* Qwen3.8-27B first run is EXL3 + MTP3 at model-card sampling ([#80](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/80)) ([abf7b2a](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/abf7b2a94f44ebb1da1ee0bd4569893afbca4120))
* Qwen3.8-27B first run is EXL3 + MTP3, prefix cache on, at model-card sampling ([abb2cf4](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/abb2cf407ebfc50c854a5225b16e8404c29856d3))

## [1.12.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.12.0...v1.12.1) (2026-11-10)


### Bug Fixes

* remove a private home-directory path from a public doc ([#78](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/78)) ([6c8311a](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/6c8311a13be3912f9ff81e0766b09abc984612d9))

## [1.12.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.11.0...v1.12.0) (2026-11-10)


### Features

* publish route and docs feeds for XeCores ([#77](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/77)) ([da5a854](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/da5a854be1ba87f394dbd04d3a3240fa67e76696))
* **ripple:** F16 build, 256K depth and session stability on two B70s ([#73](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/73)) ([57ad5ef](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/57ad5ef3de015702b7fc2a9d0da371f8bc4840f7))


### Bug Fixes

* first run keeps prefix caching on, at 32K context ([#75](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/75)) ([226da39](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/226da39f57d096c1e90cf37bd1650c1826b88f40))

## [1.11.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.10.0...v1.11.0) (2026-11-05)


### Features

* **catalog:** SC5 rows labelled lossy 241/329, README describes the parity column ([#69](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/69)) ([3169080](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/31690804d7d5ddf587d2cfc3a56b8eaab7bf9e6a))

## [1.10.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.9.0...v1.10.0) (2026-11-05)


### Features

* **catalog:** publish spec parity per row, label the EXL3 route lossy 229/329 ([#67](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/67)) ([ddf9371](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/ddf9371beb16bef75a2c147c3c7ed0e10424b1c7))

## [1.9.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.8.4...v1.9.0) (2026-11-04)


### Features

* **catalog:** draft-INT4 vs BF16-drafter cold-prefix A/B records ([#65](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/65)) ([51f90a2](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/51f90a24aeaf4872c9d4187b37fcf1e6d5a4f8b4))

## [1.8.4](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.8.3...v1.8.4) (2026-11-04)


### Bug Fixes

* **qwen38-27b:** MTP3 changes greedy EXL3 output; serve MTP off for exact code ([#63](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/63)) ([db2d5a7](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/db2d5a7fc3f02dcef10e030338adecdcf9aa1d3d))

## [1.8.3](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.8.2...v1.8.3) (2026-11-04)


### Bug Fixes

* **nemotron:** record raw-completion loops as a prompt-format cause, not a weight defect ([#61](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/61)) ([ff15125](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/ff15125ca75aa6373b3ab26cdd80d82edcf0c8c2))

## [1.8.2](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.8.1...v1.8.2) (2026-10-29)


### Bug Fixes

* **ledgers:** satisfy ruff E501/C901, ruff format, and mypy strict ([2097d3b](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/2097d3b008060e746af1cfd90b44a500cf7fa72f))

## [1.8.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.8.0...v1.8.1) (2026-10-25)


### Bug Fixes

* **triage:** ignore maintainer replies and issue-form headings ([85a84ab](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/85a84ab7afdedebd394447023538cc0598ebdb92))

## [1.8.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.7.1...v1.8.0) (2026-10-25)


### Features

* **catalog:** Ornith-1.5-122B IQ3_XXS dual-B70 capability record ([1d24085](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/1d24085b214a7bbb151fdadc0d2c8356550317fd))
* **catalog:** Ornith-1.5-122B IQ3_XXS pp2048 700 and tg128 28.1 ([5179916](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/51799160aef3509e6105ffdfe1aedd3a86474348))


### Bug Fixes

* **patches:** make worker-affinity xpu_worker hunk idempotent ([f631905](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/f6319055fd3614e67e4d25760c11a632003575cb)), closes [#38](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/38)
* **windows:** rebuild pins and XPU-only platform on NVIDIA hosts ([3755535](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/37555353bc590a1818c5d6d8df9b88d1b8944a2e)), closes [#15](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/15)

## [1.7.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.7.0...v1.7.1) (2026-10-17)


### Bug Fixes

* **recipes:** set Bolt model-card sampling on both routes ([#47](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/47)) ([5a00d06](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/5a00d06a9f0581136e9be0d0dcd5fc0b0610fc7f))

## [1.7.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.6.0...v1.7.0) (2026-10-16)


### Features

* **recipes:** Nemotron 3.5 Bolt 74B-A9B on two B70s with vLLM TP2 (AutoRound W4A16) and the full quantization guide ([5194d73](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/5194d73f1bd7a82675d995535e5883f73577f24d))

## [1.6.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.5.1...v1.6.0) (2026-10-15)


### Features

* **recipes:** Nemotron 3.5 Bolt 74B-A9B on one B70 (llama.cpp SYCL) ([57cd376](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/57cd3767ba5e409ef3dd004d5a6f6f7d166cb898))
* **recipes:** Nemotron 3.5 Bolt 74B-A9B on one B70 with patched llama.cpp SYCL ([415809b](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/415809b9d8a389941ea8556c23456f1948813c78))
* **recipes:** Nemotron Bolt context up to 262,144 tokens (CTX setting, capability record), launcher bound to localhost ([a67ed3e](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/a67ed3ee32365aa7931fbf4ce9f0b5ab98efbca1))
* **recipes:** pin the Nemotron Bolt image digest and report the image check ([622aca8](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/622aca8267fbb3f170bad32f0f7491317b883190))

## [1.5.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.5.0...v1.5.1) (2026-10-15)


### Bug Fixes

* **serving:** prefix cache on for Nemotron DFlash after its second host check; one agent per card on EXL3 ([81d4c78](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/81d4c7842ec45a12671f5e51d094dfa85917f484))

## [1.5.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.4.1...v1.5.0) (2026-10-15)


### Features

* **catalog:** SC_5.00bpw_H6 mixed-bit records — paired A/B + capability, pinned to sc5-mixedk-ab-20261012 ([b4464f7](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/b4464f7ebda578027b898781e349643c5e94b38c))
* **catalog:** SC5 context-capacity capability record (2026-10-14) ([a3bced5](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/a3bced5e62d3d860cc9c1b52dad3438e48a4d487))
* **catalog:** SC5 int8-vs-fp16 prefill served-KL and cold-prompt cost capability records (2026-10-14) ([2412995](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/2412995ecbb89363b51ffde7264ddd056d42ec7f))
* **catalog:** SC5 KL screen, V6 check and exl3xpu-mixedk 20261013 pin records; EXL3-XPU + image matrix update ([c79bb75](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/c79bb751801b07e7b62c6f0d511895ae330421a8))

### Other changes

Titles release-please does not list: a type it has no section for (`serving`, `research`, `nemotron`) or no type at all. They still ship.

* nemotron: keep DFlash serving cache-off after the 2026-10-15 host check (answer tests failed); other recipes stay cache-on ([3d80fc8](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/3d80fc818f054923ad99e68d0d37cff26cbe6bf5))
* serving: prefix caching on by default in every serving recipe; cache-off kept only on benchmark commands (labelled cold-input benchmarks only) ([0b7669f](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/0b7669f89ac2acde90ccc873c7135b59d65bb238))
* research: correct FP8 KV size (32 KiB/token: 4 GiB at 131K) and 'byte floor' wording per 2026-10-14 audit ([fbdbd19](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/fbdbd19b76ec77d687c74da85e035d79bbda4b33))
* Add recipe request issue form ([5f3b0e2](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/5f3b0e249b98f9c2f94781cec0bb017c03eed397))
* research: import sanitized B70-DOCS lab knowledge base (research/b70-docs/) ([299831c](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/299831c7724eed84d86dfbe6de174038baa9bf2d))

## [1.4.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.4.0...v1.4.1) (2026-09-27)


### Bug Fixes

* **claims:** +33-42% paired-median cap scaling (was +38-42 on stale 17.8 baseline); ALU-bound -&gt; unproven upstream hypothesis; W4A16 closure narrowed to tested export paths; 262K = capacity vs 131K proven completion ([8217736](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/82177369801f15c6749c2b2865babbbafa99010c))
* **evidence:** EXL3 262K claim upgraded — real 261,920-token completion w/ needle retrieval (was capacity-only) ([732efc0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/732efc0949c4b95418a002f4df7a8f818bfdeb9a))

## [1.4.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.3.0...v1.4.0) (2026-09-27)


### Features

* **assets:** commit rendered comparison SVGs ([d71532f](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/d71532f2c9aab19a2b3ae99ae456d03ae8d5f2a1))
* **catalog:** EXL3 route records + OpenVINO GenAI envelope + Cascadia capability; exl3/autoround-vs-exl3 campaign evidence; regenerate catalog ([deac5c5](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/deac5c561156bac8d74dd52169d933b4f3fc85c8))
* **catalog:** EXL3 route records for CAM-2026-AUTOROUND-VS-EXL3 ([55eefea](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/55eefeaeaa1e47b9e34b2fd20f55ffc1a8125c6c))
* **catalog:** OpenVINO GenAI envelope + Cascadia capability records (uncommitted prior work landed); fix evidence pins ([59aa043](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/59aa043cc2f617d66b1caa45a13ce6bbfac8c06f))
* **charts:** exl3xpu decode-ctx + vllm-w4a16 decode-ctx SVGs (rendered from chart-inputs, vision-QA pass); EXL3-XPU doc embeds; 150W cappair median corrected 17.8-&gt;18.4 ([76b2c92](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/76b2c92afeec2e45568f2aa5e5ac6a6aef2258d2))


### Bug Fixes

* untrack stray brag-output/ work dir committed accidentally (exceeds 1MiB file gate) ([4a128a1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/4a128a1d2f18e571321fe0c46f8bc7fada31ba48))

## [1.3.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.2.4...v1.3.0) (2026-09-20)


### Features

* **ux:** product overhaul with human START.md, inverted README, stack doctor, canary probes, and APC+MTP guards ([e91d2c3](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/e91d2c328a3270c368a385ba255654dfa38085d0))


### Bug Fixes

* **lint:** format, mypy types, and line lengths for doctor and canary scripts ([b24d260](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/b24d2601fd6bba576b4a93e9fc2c99b302865cdc))
* **qwen38-27b:** tool-calling flags on all serve commands; qwen3_xml parser guidance ([6dab23f](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/6dab23fcb0b7faa19a3fc6c0c6d409ccf390b6e8))
* **qwen38-27b:** tool-calling flags on all serve commands; qwen3_xml parser guidance ([dfd132b](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/dfd132bd45b9dcc31a3c88269028e5f6e247958b))

## [1.2.4](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.2.3...v1.2.4) (2026-09-15)


### Bug Fixes

* **data:** stale OV numbers swept; Cascadia split as its own engine ([150bed4](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/150bed477cba66d18f656a91afec13e2a14c6f2b))
* **data:** stale OV numbers swept; Cascadia split as its own engine ([676c371](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/676c371f8e16a74ae505638486fbaa7b1e4b2098))

## [1.2.3](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.2.2...v1.2.3) (2026-09-15)


### Bug Fixes

* **docs:** finish folder unification — remaining bare qwen38-27 mentions in FEATURE-FLAGS now point at qwen38-27b ([443362e](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/443362e9592cc6aa3ee0d3eccf25137c36385d93))

## [1.2.2](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.2.1...v1.2.2) (2026-09-15)


### Bug Fixes

* **ci:** repair BENCHMARK-CATALOG link + add FP8 TP2 measured sweep as pinned record (26 rows) ([83fbdb2](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/83fbdb270746c9b9c95fc8551332f66770883f95))
* **ov:** correct 256K overclaim — full-protocol ceiling 128K; capacity probes labeled ([4583e84](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/4583e84e192b25467f75afd9d4b1619cca4499f9))
* **ov:** correct 256K overclaim — full-protocol ceiling is 128K; 196K-256K are 40-token capacity probes ([9b34742](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/9b347420b132da1e15e755d35467d4b65f591009))
* shorten FP8 TP2 catalog record wording for mobile rendering ([472cb40](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/472cb40c13a222233a0d791c93d7d4863c6e4b1c))

## [1.2.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.2.0...v1.2.1) (2026-09-15)


### Bug Fixes

* **ci:** repair BENCHMARK-CATALOG link + add FP8 TP2 measured sweep as pinned record (26 rows) ([83fbdb2](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/83fbdb270746c9b9c95fc8551332f66770883f95))
* shorten FP8 TP2 catalog record wording for mobile rendering ([472cb40](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/472cb40c13a222233a0d791c93d7d4863c6e4b1c))

## [1.2.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.1.1...v1.2.0) (2026-09-13)


### Features

* **flash-next:** publish MTP draft-head + fused multi-token MoE kernel patches ([72dc153](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/72dc15382656bec35d2a7e4d6518f8a7298ba01d))


### Bug Fixes

* **flash-next:** document multi-token kernel ids-transpose fix (wrong experts in verify; quality restored, speed unchanged) ([31b3707](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/31b370710d95a023fe7d1c05f536983f59594790))

## [1.1.1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.1.0...v1.1.1) (2026-09-11)


### Bug Fixes

* **flash-next:** repin evidence to full post-rebase SHA ([0565f3a](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/0565f3a52896a06dbba605b93a9690584c0dfaab))

## [1.1.0](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/compare/v1.0.0...v1.1.0) (2026-09-10)


### Features

* add canonical benchmark catalog ([c0aaa71](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/c0aaa713ce63a6db86f6ced2bd7ce898cac4d6f5))
* **gates:** readiness hardening - CI, quality gates, structured logging, docs ([e32d3fd](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/e32d3fdd6ad61524e87d809241d471f6f7bbb205))
* **patches:** add worker affinity (TP2/PP2) and FP8 W8A16 linear reroute patches ([0f876e1](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/0f876e141c7a45b9db6081fba53b207b150206ca))
* **templates:** hardware result issue template for B50/B60/B65 and other B70 counts ([e4fef2e](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/e4fef2ea9a99c5767a17a2f26c494ac812f43881))


### Bug Fixes

* guard draft INT4 under tensor parallelism ([d9c95e5](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/d9c95e5cb54fa5588f871b09e1fdd0162180da39))
* **qwen38:** compact+scatter GDN split (v5) and int64-only ptr wrap ([db20e00](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/db20e002fee4bc14180e7f851fd0d82473fa6273))
* **qwen38:** concurrency + pointer-safety patches for concurrent MTP4 serving ([455e913](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/455e9133dfcf1b67b1e4aa678868ae55f0e8ec86))
* **scripts:** make host-preflight stdlib-only (psutil -&gt; /proc/meminfo) ([99a170c](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/99a170c388ee7d4006fa63457cdcff6e3d9b4f62))


### Performance Improvements

* **qwen38:** INT4 speculative draft (Phase S+M1) for higher MTP decode ([aa363ca](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/commit/aa363cad7b484173b6a228224cb005f8c16bcd4d))
