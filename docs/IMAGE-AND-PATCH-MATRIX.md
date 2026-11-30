# vLLM XPU Image and Patch Matrix

This cookbook has **separate vLLM generations**. Pick the **family** first,
then apply **only** that row’s “Apply” list. The last column is a
**denylist**, not a second patch list.

> **Environment verification:** Run `python3 scripts/doctor.py` to inspect your host driver,
> GPU count, and Level Zero permissions before pulling containers.

### Patch Lifecycle Taxonomy

- `[REQUIRED]`: Mandatory on the pinned image digest for the recipe to function correctly.
- `[UPSTREAM-MERGED]`: Merged upstream in vLLM or `vllm-xpu-kernels`. Do NOT apply if rebuilding from modern upstream git.
- `[RETIRED]`: Superseded by newer kernel implementations or replaced by alternative overlays.
- `[DENYLIST]`: Explicitly incompatible with this model family. Applying causes build failure or silent output corruption.


| Family | Image digest | Apply, in this order | Never apply on this family |
|---|---|---|---|
| Qwen3.6 Pi / dense 27B | `…2c427ef477da…` | Qwen MTP: `patch_mtp_nightly.py` then `patch_mtp_boundary.py` | Nemotron grouped-topk / SSU (Nemotron-only) |
| Nemotron-3.5-Lightning DFlash | `…1da0a9548545…` | Nemotron: `patch_xpu_grouped_topk_native_v2.py` then SSU B8/W4 | Qwen MTP patches (Qwen-only) |
| Qwen3.8-27B EXL3 (exl3xpu engine), single B70 — **primary route** | `ghcr.io/0xsero/exl3xpu@…21412bdd7535…` | No local patches — plugin baked in. Launch `serve.py models/qwen3.8-27b-exl3-4.00bpw --gpu 0 --model-path <dir> --set vllm.gpu_memory_utilization=0.90`; requires an isolated dockerd on a big disk. [Recipe](qwen38-27b/EXL3-XPU.md). | All vLLM-XPU patch lists (different engine build). bf16 KV (fp8 only). gmu ≥0.965 on a dirty card. |
| Qwen3.8-27B GPTQ-INT4, single B70 — **legacy: W4A16 class fails exact-answer battery (answers 30); prefer EXL3** | `…f01e24f6c7ff…` | Qwen MTP: `patch_mtp_nightly.py` then `patch_mtp_boundary.py`. Optional mixed-batch: compact+scatter `patch_gdn_mixed_split_v5.py`. Optional MTP speed: `patch_draft_lmhead_int4.py` then `patch_draft_mtp_int4.py` (`B70_DRAFT_LMHEAD_INT4=1`, `B70_DRAFT_MTP_INT4=1`). Optional correctness when `--enable-prefix-caching` is ON: `patch_fix_accepted_sync.py`, `patch_fix_backward_copy.py`, `patch_fix_eagle_drop.py` (hybrid MTP + align; dry-run without GPU via `scripts/verify-mtp-apc-fixes.sh`; context in [RELIABILITY-REPORT](RELIABILITY-REPORT.md) §1). [Recipe](qwen38-27b/QWEN38-VLLM-XPU.md). | Nemotron grouped-topk / SSU. FP8 W8A16/small-M patches. Original full-buffer GDN split (OOB on kernels 0.1.12.3). DFlash 2 / PR #52816 is **not** an apply-list item: overlay can load, measured accept ~0.71 (target-state mismatch) |
| Qwen3.8-27B FP8 W8A16, dual B70 TP2 | `…f01e24f6c7ff…` + rebuilt matching `vllm-xpu-kernels 0.1.12.3` | Source build: `vllm-xpu-kernels/apply_smallm_patch.py`, then `fix_smallm_placement.py`. Runtime: `patch_fp8_stack.py`; add `patch_fp8_hybrid.py` for hybrid W8A8-prefill/W8A16-decode mode; add `patch_vllm_worker_affinity.py` plus the dual-B70 oneCCL/SYS_PTRACE contract. [Recipe](qwen38-27b/FP8-TP2-W8A16.md). | GPTQ draft-INT4 overlays, Qwen BF16-draft MTP patch pair as a substitute for the FP8 model's native MTP weights, Nemotron grouped-topk / SSU. Do not use the FP8 values as GPTQ benchmarks. |
| Ornith-1.5-35B-A3B | `…f01e24f6c7ff…` (same nightly as Qwen3.8) | `patch_mtp_boundary.py` for exact max-len MTP. `patch_mtp_nightly.py` already-in-image if `dynamic` excludes `mtp`. **Default DraftINT4** (`B70_DRAFT_LMHEAD_INT4=1`, `B70_DRAFT_MTP_INT4=1`): launcher `DRAFT_INT4=1`. Weights: MixedCal-v2 experts-only GPTQ ([MIXEDCAL-V2.md](ornith15-35a3/MIXEDCAL-V2.md)). Recipe: [ORNITH-VLLM-XPU.md](ornith15-35a3/ORNITH-VLLM-XPU.md). | Nemotron grouped-topk / SSU. GDN mixed-split v5 on C1. Do not expect the v0.21 native-int4moe 204.6 path on this image. |
| Ornith-1.5-122B UD-IQ3_XXS (llama.cpp SYCL, two B70s) | llama.cpp `server-intel-b11429@sha256:3353d968ed8987612b7859828d14d205413567baafed00a90d71d0c23e63d7ba` (not a vLLM image) | No vLLM patches. Layer split `50,50`, `-ngl 99`, `-fa on`, `-ctk q8_0 -ctv q4_0`, `-b/-ub 2048`, 131K default. llama-bench n=5: pp2048 700.07, tg128 28.10. Artifact: Unsloth `Ornith-1.5-122B-UD-IQ3_XXS.gguf` (49,515,667,712 bytes). [Recipe](ornith15-122b/ORNITH15-122B-LLAMACPP.md). | All vLLM Qwen MTP / FP8 / Nemotron / Ornith-35B patches. SGLang DFlash2 (`incoai/Ornith-1.5-122B-DFlash2`). Q4_K_M / UD-Q3_K_XL / EXL3 4 bpw / FP8 on 64 GB. |
| Qwen3.8-Flash-Next no-spec fallback (llama.cpp SYCL, two B70s, C1) | llama.cpp `9723942adc518b43c4b95dc4dce6906903eb5e09` (not a vLLM image) | `patches/llamacpp-sycl/flashnext-arch-overlay.patch`, then `sycl-fused-mmvq-and-gpu-group.patch`. Pick one `GGML_SYCL_F16` binary. [Recipe](qwen38-flash-next/QWEN38-FLASH-NEXT-LLAMACPP.md). | All vLLM Qwen MTP / FP8 / Nemotron / Ornith patches. Do not apply the older split SYCL files on top of the combined kernel patch. Do not apply the `52d4268` MTP/MT pair on this pin. 8K/16K/128K are context, not concurrency. |
| Qwen3.8-Flash-Next MTP + fused multi-token MoE kernel (leader) | llama.cpp `52d42686560a9e8f441f9b9780c8890c37d2802d` (not a vLLM image) | `patches/llamacpp-sycl/qwen4exp-mtp-draft-head.patch`, then `sycl-fused-mmvq-mt.patch` (`mul_mat_vec_q_moe_mt`, M=2..8). IQ3_S/IQ4_NL fused MMVQ is already in this pin. Kill-switch `GGML_SYCL_MT_OFF=1`. [Recipe](qwen38-flash-next/QWEN38-FLASH-NEXT-LLAMACPP.md) §MTP. | The `9723942` pair (`flashnext-arch-overlay.patch`, `sycl-fused-mmvq-and-gpu-group.patch`). All vLLM Qwen MTP / FP8 / Nemotron / Ornith patches. |
| Qwen3.8-27B Q4_K_M, llama.cpp SYCL `-sm tensor`, two B70s, C1 (local patch, screen 2026-11-19) | llama.cpp `78e05298f0d68abff41d08d79fa7469264b2aff0` (not a vLLM image) | `[REQUIRED]` for the two-card speed-up: `patches/llamacpp-sycl/sycl-tp-p2p-0001-peer-copy-allreduce.patch`, then `sycl-tp-p2p-0002-peer-store-mode-2.patch`; run with `GGML_SYCL_TP_P2P=2`, `SYCL_ENABLE_DEFAULT_CONTEXTS=1`, `UR_LOADER_USE_LEVEL_ZERO_V2=0`, `SYCL_CACHE_PERSISTENT=0`. Unset the switch for the stock path. [Recipe](qwen38-27b/RECIPES-B70.md#7-llamacpp-gguf-on-two-cards-local-patch). | `GGML_SYCL_TP_P2P=1` (leaks, segfaults); all vLLM patch lists |
| Nemotron 3.5 Bolt 74B-A9B (llama.cpp SYCL, one B70, C1) | `ghcr.io/sergiiob/llama.cpp-sycl-b70:b11669-bolt@sha256:c1b871ee87d2790e92605e89d8fa40c41a61afa128bdce55da0f9fba22e3d042` (llama.cpp `620d2225cc436ab0b001e3200e590e3b286ef9ab`, tag `b11669`; bundles compute-runtime 26.18.38308.1 / IGC 2.34.4; not a vLLM image) | Patch is in the image. Source rebuild: `patches/llamacpp-sycl/llama.cpp-620d2225c-b70-bolt.patch` (SHA-256 `51fe97fd2f76ee04adddcf4fc2c0fcb4158fed49d411edee0145a5b736f972f7`), then upstream `.devops/intel.Dockerfile` target `server` with `GGML_SYCL_F16=ON`. Runtime env `GGML_SYCL_GROUPED_MAX_ROWS=0`. Catalog numbers come from a native build of the same source on host compute-runtime 26.05 / IGC 2.28.4; the image decodes about 6% slower on the same card, cause not isolated. [Recipe](nemotron35-bolt-74b/NEMOTRON-BOLT-B70-LLAMACPP.md). | Flash-Next llama.cpp patches (`flashnext-arch-overlay.patch`, `sycl-fused-mmvq-*.patch`, `qwen4exp-mtp-draft-head.patch`). All vLLM patches, including Nemotron-Lightning grouped-topk / SSU. Upstream `server-intel-b11669` runs the model without the fixes and was not measured. |
| Nemotron 3.5 Bolt 74B-A9B AutoRound W4A16 (vLLM XPU, two B70, TP2) | `vllm/vllm-openai-xpu@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` (vLLM 0.31.0) | Applied at container start by `benchmarks/nemotron35-bolt-74b/tp2-entry.sh`: `patch_vllm_worker_affinity.py` (on 0.31.0 the Mamba pointer wrap is upstream; its anchor miss is expected, the wrapper checks the spawn and worker markers), then `patch_xpu_moe_topk_pad.py` (pads TopK 9 to 10 with router weight 0; output unchanged, about 11% more routed-expert work). Required env: the dual-B70 oneCCL contract plus `CCL_KVS_IFACE=lo FI_TCP_IFACE=lo VLLM_HOST_IP=127.0.0.1` with `--network host`. [Recipe](nemotron35-bolt-74b/VLLM-TP2-AUTOROUND-W4A16.md). | The llama.cpp Bolt patch and image. Nemotron-Lightning grouped-topk / SSU. Qwen MTP / FP8 patches. Do not mix numbers with the one-card llama.cpp route. |
| Inkling 2 Mini native NVFP4/MXFP8 (vLLM XPU + `vllm-inkling2-xpu`, one B70, C1; primary route 2026-11-22) | `vllm-0.34.0rc1.dev1133+g647a76866.xpu` (`647a76866b4559a74e27d1c6b55fbffe85c07ce4`, wheel sha256 `7f16548be2192e6ce7cf2d77a96b4b04418648a5178b3bfa9c15e13f042520fb`) + `mgaruccio/vllm-inkling2-xpu` @ `2e9d28b04ff23f5d9996a221ffaa0ae3a440d8f9` (`torch==2.15.0+xpu`, `triton==3.9.0+xpu`, `vllm-xpu-kernels==0.1.17`) | 1 required patch: `patches/inkling2-mini-vllm-xpu/pr69186-logits-processor.patch` (upstream PR #69186 FP32 `lm_head` fast path; skip once merged). Optional opt-in kernel (`INK2_CUTLASS_MOE=1`, default `0` = exact stock plugin): `patches/inkling2-mini-vllm-xpu/build-nvfp4-cutlass-xe2.sh` (`nvfp4_xe2_ext.cpp`, `moe_cutlass.py`, `vllm-inkling2-xpu-cutlass-optin.patch`; AOT `bmg_g31` native NVFP4+MXFP8 CUTLASS Xe2 grouped GEMM). Further opt-ins (all default `0`): `INK2_SYCL_DECODE_ATTN=1` (`build-sycl-decode-attn-xe2.sh`, AOT `bmg_g31` SYCL `M=1` decode attn), `INK2_HYBRID_PREFIX_SDPA=1` + `INK2_ESIMD_DECODE_ATTN=1` (`inkling2-hybrid-sdpa-esimd.patch` via `build-esimd-decode-attn-xe2.sh`, requires Apply 3 `vision-fp8kv` + Apply 4 `sycl-decode` first; chunked oneDNN prefix SDPA + ESIMD `PagedXmx` decode), `INK2_RING_PREFIX_CACHE=1` (`install-ring-prefix-cache.sh` + `--enable-prefix-caching`; §I, 2026-11-24). Serve unmodified `thinkingmachines/Inkling-2-Mini@ed40e7da` with `benchmarks/inkling2-mini/launch-inkling2-mini-vllm-xpu.sh` (`mbt=2048` for 106K DSpark / 200K no-spec; `mbt=1024` for 163K DSpark / 256K no-spec). [Recipe](inkling2-mini/INKLING2-MINI-VLLM-XPU.md), [apply notes](../patches/inkling2-mini-vllm-xpu/APPLY.md). | Running without PR #69186 (`DNR-042`, -30% decode and -1.22 GiB KV); `--max-num-batched-tokens 4096/8192` (collapses SWA KV ceiling to ~7K); GPTQ INT4 conversion (`DNR-041`); TensorFold/llama.cpp GGUF patch stacks; prefix caching without the ring guard (#53912 divergent resends); `--max-num-seqs >1` with the ring flag |
| Inkling 2 Mini native NVFP4/MXFP8 (optional sparse-history source route, one B70, C32) | Upstream vLLM `0085facc58dedeef757aca3f51d6508e2ef9b148` (includes #69186); Torch `2.15.0+xpu`, Triton `3.9.0+xpu`, vLLM XPU kernels `0.1.17`; `thinkingmachines/Inkling-2-Mini@ed40e7da` | Cherry-pick [#69444](https://github.com/vllm-project/vllm/pull/69444) in order: `0811005c59b750e63f9bd6658842fa7d529b8e21`, `34a0975f5c9dcee1c88742aacb38de841c3eb7e2`. Install [XPU plugin `677db18`](https://github.com/mgaruccio/vllm-inkling2-xpu/commit/677db18d0129703b529270fe75052272f0e2834a), build its CUTLASS Xe2 extension, and launch `INK2_PROFILE=sparse-409k`. [Recipe](inkling2-mini/INKLING2-MINI-VLLM-XPU.md#separate-source-route-sparse-conv-history-69444). | Do not apply the older wheel's #69186, vision/FP8, hybrid/ESIMD, or ring overlays. Keep default prefix retention, no KV connector, and no microbatching. |
| Inkling 2 Mini Track 1 (experimental source recipe; native NVFP4/MXFP8 target, W4 DSpark drafter, one B70) | Same upstream `0085facc58dedeef757aca3f51d6508e2ef9b148` and XPU runtime as `sparse-409k`; separate environment | Apply the same two #69444 commits in the order above, then cherry-pick only the [DSpark early-stop commit `d16280ff18`](https://github.com/mgaruccio/vllm/commit/d16280ff18c243b73323a361cefab6a5f7164e74). Install the [XPU plugin at `26cf446`](https://github.com/mgaruccio/vllm-inkling2-xpu/commit/26cf4460eb60d6f6d9e78db1a580c1aebf532d42) and rebuild its native Xe2 extension. Do not apply legacy wheel overlays or the single-slot ring cache. | [Track 1 reproduction candidate](inkling2-mini/INKLING2-MINI-VLLM-XPU.md#experimental-track-1-reproduction-candidate); not release-gated or a replacement for `sparse-409k`. |
| Inkling 2 Mini UD-Q4_K_XL (TensorFold XPU research build, one B70, C1; 2026-11-21) | TensorFold fork tag `b70-inkling2-mini-20261121` = `e47dc7ae8e06c9cdefb846e01cf4671bad6cb3db` (21 commits on upstream `ea5576501`; not an image, not upstream) | No patches: build the tag with `benchmarks/inkling2-mini/build-tensorfold-xpu.sh` (Zig 0.17.0, `zig build xpu-inkling2`, ocloc 26.05.37020.3); it checks `.text` / `.rodata` / `.data` against the measured binary. Serve with `tools/xpu/inkling2_serve.py`, no `INK2_*` variable. [Route](inkling2-mini/INKLING2-MINI-TENSORFOLD.md). | The llama.cpp patches 0001–0006; upstream TensorFold `inkling2` (an Inkling 2 Small host package with no XPU forward); any other family's TensorFold flags |
| Inkling 2 Mini UD-Q4_K_XL (llama.cpp SYCL, one B70, C1; research recipe 2026-11-21) | llama.cpp `919794500475862f6768c353255469dc661cb734` + merge PR #32695 `6196d980` + merge PR #32218 `78d77942` (tree `9998cc28`; not a vLLM image, no published image) | `patches/inkling2-mini-llamacpp/0001` … `0006` with `git am`, in order (tree `b1d97b7b`); `benchmarks/inkling2-mini/prepare-llamacpp.sh` checks both trees. Run with `GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_XMX_GATHER_TYPES=32767 SYCL_CACHE_PERSISTENT=0`; the gather mask keeps 0002 off (output equal to the 0001-only build: KL 0, greedy 5/5). [Recipe](inkling2-mini/INKLING2-MINI-LLAMACPP.md), [apply notes](../patches/inkling2-mini-llamacpp/APPLY.md). | 0002 as a default (lossy, DNR-039); upstream `master` after #32694 with the unsloth root-folder file (DNR-038); every other family's llama.cpp patches; all vLLM patch lists |
| Hy4-Flash native `.strata` (Strata SYCL `strata-hy4-sycl`, two B70s, C1; primary route 2026-11-23) | `Niko1221/Strata` **v0.2.20** `a34979fc94f3d126b9bb8210f4ad311345688b52` source build via `build_hy4_sycl.sh bmg` (not an image; icpx 2026.1.1 + oneMKL 2026.1) | `[REQUIRED]` `patches/hy4-flash-strata-sycl/strata-hy4-b70-opt.patch` (SHA-256 `1f55fecc…`; grouped XMX prefill + `pf_cap_p` overread fix + exit drain + `--peer-vram-experts-gb` + `HY4S_STEP_TIMING`). Same-binary stock control via env, no re-patch: `HY4S_PEER_PF_LEGACY=1 HY4S_PEER_DEC_SG32=1`. Serve `strata-engine/Hy4-Flash-Strata@995bac22` SQ-64 + Engram-Q8 packs with `benchmarks/hy4-flash/launch-hy4-flash-strata-sycl.sh` (`--vram-experts-gb 17 --peer-vram-experts-gb 25 --ram-experts-gb 36 --kv-host-above 131072`). [Recipe](hy4-flash/HY4-FLASH-STRATA-SYCL.md), [apply notes](../patches/hy4-flash-strata-sycl/APPLY.md). | `--vram-experts-gb` ≥19 on the primary (transient 0 MiB free); `--draft dfly2` as a default (parity unverifiable, opt-in only); `HY4S_XMX_I8` (DNR-043); `STRATA_CPUEXP_ACT=q8` (DNR-044); GGUF artifacts (engine needs native `.strata` + EngramShard); all vLLM/llama.cpp patch lists |
| Hy4-Flash Q3_K_M GGUF (llama.cpp `hy_v4_flash`, two B70s, C1; fallback) | llama.cpp upstream [PR #32517](https://github.com/ggml-org/llama.cpp/pull/32517) head `fc0b8338a9ba02c04499e9bd291821648c97f7d3` (open, unmerged; not a vLLM image) | No cookbook patches. `-ngl 43 -ts 16,27` + per-layer `-ot` expert split, `-c 12288`, `-b 2048 -ub 512 -t 8`, `-lm mmap` lazy Engram, `SYCL_CACHE_PERSISTENT=0`. Screen 2026-11-22/23: 11.33 tok/s decode, 189 tok/s prefill @8K, 4/5 gate. [Recipe](hy4-flash/HY4-FLASH-STRATA-SYCL.md) §7. | All Strata/vLLM patch stacks; `.strata` packs (different artifact); `-lm none` (no gain, −37 GiB MemAvailable); `-t 16` (thread oversubscription on CPU expert GEMMs) |

## 2026-10 runtime refresh (launcher-pinned generation)

The B70 Launcher recipes and custom-artifact templates moved off the
Aug/Sep pinned digests to current upstream releases. These pins are
**registry-verified** (digest resolves to the named tag) and **source-compat
verified** (each bundled patch was applied against the matching upstream
source tree, GPU-free). Runtime performance on the new images is a **new
measurement generation** — do not cite the tables below for these images.

| Runtime | Pinned reference | Notes |
|---|---|---|
| vLLM XPU (Qwen MTP / DFlash / generic / TP2) | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` | `dflash` is a native speculative method in v0.31.0. The grouped-topk router patch still applies: vLLM `main`/v0.31.0 still gates the fused op behind `is_cuda()` and `native_grouped_topk` is not upstreamed. SSU B8/W4 tuning unchanged. |
| OpenVINO Model Server | `openvino/model_server:2026.4.1-gpu@sha256:a928903fe429f1e3e27107cc45932d30d95febfd2d1159dc50869c3eac76fc58` | GPU.0/GPU.N device targeting; `cache_interval_multiplier` long-ctx path unchanged. |
| llama.cpp SYCL server | `ghcr.io/ggml-org/llama.cpp:server-intel-b11429@sha256:3353d968ed8987612b7859828d14d205413567baafed00a90d71d0c23e63d7ba` | Replaces the floating `server-intel` tag. `draft-dflash`, `draft-mtp`, `ngram-*` spec types present. |
| Intel llm-scaler vLLM (AutoRound route) | `intel/llm-scaler-vllm:0.26.0-b2@sha256:52218ad85513ab6686d4c090c83c2bd8c5b02423c63aa4dabd41837fe641fe3b` | Generic launcher path; no local patch scripts mounted. |
| EXL3 XPU | `ghcr.io/0xsero/exl3xpu:0.1.0@sha256:21412bdd7535e9c653eeb3d099dce3bc79a83d440def2cd9556111c79c870fa8` | Unchanged — `0.1.0` already resolves to the pinned digest. |
| EXL3 XPU mixed-K (SC_5.00bpw_H6 route) | `ghcr.io/sergiiob/exl3xpu-mixedk:20261014@sha256:933eda54bb51a2e8a6669a70f5a2d7696fabd12a5f8b7c469df02fdfecc79d3a` | Built from the `0.1.0` base above plus the mixed-K patch set at commit `244f57e5c220a5ea6e438869fa996c5b7e96ca75`. Patches and image source: [SergiioB/exl3xpu-mixedk](https://github.com/SergiioB/exl3xpu-mixedk) (README lists every check). Same serve.py contract as the 4.00bpw recipe. One command: `b70 launch qwen38-27b-sc5` with b70-launcher 0.6.3+, which pins this digest (0.6.2 pins `20261013`). `20261013@sha256:5e2d1fab3a8ba559b4d3af7fb1fa5eeff324c4f4274847e3079ec2d57c698ba4` has the same 21 filesystem layers; `20261014` changes only the OCI labels. Prior pin `20261012c@sha256:7bb0c5cfed8a35da8f4db0034338d8dbe5f53731253d96ea8f1db2b5bddd4a40` behaves the same as `20261013` (46/46 kernel checks, 6/6 canaries, 3/3 long prompts, greedy decode 70.32 vs 70.29 tok/s; [check](../results/qwen38-27b/sc5-image-20261013-check/README.md)). SC_5.00bpw_H6_V6 weights do not load on this image. [Recipe](qwen38-27b/EXL3-XPU.md#mixed-bit-sc_500bpw_h6-quality-pick). |

Host driver/runtime baseline for this generation: Intel compute-runtime
**26.35** (Level Zero), xpu-smi **2.1.0** (note: 2.x renamed several
subcommands/metrics vs 1.x), oneAPI 2026.x toolchain for native SYCL builds.

Patch apply-compat on `vllm-openai-xpu:v0.31.0` (source-tree test): the Qwen
MTP pair, worker-affinity, and champion-stack overlays apply cleanly;
`patch_xpu_grouped_topk_native_v2.py` targets are intact (`is_cuda()` gate
unchanged). A clean source apply proves anchor compatibility only — it does
not prove runtime correctness, stability, or speed. Re-measure before citing.

The generations below remain the **benchmarked** evidence; the refresh above
is the **shipping default** pending new measurements.

The **Windows 11 standalone kits** ([qwen38-27b/WINDOWS-STANDALONE.md](qwen38-27b/WINDOWS-STANDALONE.md),
[`windows/`](../windows/)) are not a new generation: they build from the same
Qwen3.8 `f01e24f6` digest. Image tag **2026.08.19** applies the Qwen MTP pair
(SHA-256-verified against `5c6b6b1`) **and** the optional mixed-split v5 +
draft-INT4 S+M1 patches, with prefix cache **on** for serving. Serving APC-on + MTP on this family also wants the three correctness fixes below (§1 of the reliability report). `DRAFT_INT4=0`
recovers the 18 August BF16-draft path. Display-attached VRAM pin (0.75 +
4.30 GiB fp8 KV, 100K; bumped from 4.25 on 2026-08-22 for headroom) is
otherwise unchanged.

Nemotron-3.5-Lightning DFlash is a **second generation**. It uses a newer
public digest than the Qwen3.6 Pi matrix below. Do not mix patch lists.

## Upstream status (checked 2026-09-05)

Pinned cookbook images are older than this table. Their Apply lists above
still stand. Skip a patch only when the tree you are building from already
contains the equivalent.

| Patch | Upstream (2026-09-05) | User action |
|---|---|---|
| `0002-muse-paged-decode-tuple.py` | **In.** [vllm-xpu-kernels#526](https://github.com/vllm-project/vllm-xpu-kernels/pull/526) merged 2026-08-14. `16,128,64,false,true,false` is on kernels `main`. | Do not apply when rebuilding from current kernels. |
| Muse architecture overlay | **In.** [vllm#51655](https://github.com/vllm-project/vllm/pull/51655) merged 2026-08-14. | No local overlay on current vLLM. Public Muse recipe is still llama.cpp. |
| `0001-zero-xe2-grouped-gemm-atomic.py` | **Not in.** [vllm-xpu-kernels#524](https://github.com/vllm-project/vllm-xpu-kernels/pull/524) open. kernels `main` still has `at::empty` for the Xe2 scheduler counter. | Still apply before a kernels rebuild if you need temp-0 graph-replay determinism. |
| `patch_xpu_grouped_topk_native_v2.py` | **Not in vLLM.** [vllm#52159](https://github.com/vllm-project/vllm/pull/52159) closed 2026-09-02 without merge. Native grouped_topk kernel is in kernels via [#527](https://github.com/vllm-project/vllm-xpu-kernels/pull/527) / PyPI `0.1.14.1`, but vLLM `main` still gates the fused op with `is_cuda()`. Successor [vllm#53580](https://github.com/vllm-project/vllm/pull/53580) is open. torch NaN `topk` fix is in [torch-xpu-ops#4986](https://github.com/intel/torch-xpu-ops/pull/4986) (merged). | Still required on the pinned Nemotron `1da0a954` / kernels `0.1.12.3` image. |
| Qwen MTP pair, GDN mixed-split v5, draft-INT4 S+M1, worker affinity, APC trio (`patch_fix_*`) | **Not in.** [vllm#47828](https://github.com/vllm-project/vllm/pull/47828) (MTP GPTQ), [vllm#48375](https://github.com/vllm-project/vllm/pull/48375) (drop_eagle), [vllm#53919](https://github.com/vllm-project/vllm/pull/53919) (accepted-token sync), [vllm#54165](https://github.com/vllm-project/vllm/pull/54165) (align cache) are open. MambaManager on `main` still ignores `drop_eagle_block`. | Still required on the pinned Qwen images. |

## Known limitation: Qwen3.6-35B-A3B FP8 TP2 graph capture

The official `Qwen/Qwen3.6-35B-A3B-FP8` checkpoint loads and compiles on two
B70 cards with image `…f01e24f6c7ff…`, but graph capture fails in
`vllm_xpu_kernels.moe_utils.ref_fused_moe`:

```text
RuntimeError: wait method cannot be used for an event associated with a command graph.
```

`--enforce-eager` reaches a healthy server but was measured at about 3 token/s,
so it is an isolation control, not a usable recipe. This is an FP8 MoE graph
path limitation, not a weight-load or MTP-draft failure. Reproducer and full log:
[issue #10](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/10).

## Dual-B70 multi-GPU (TP2 / PP2)

Serving one model across both cards needs **both** pieces — the affinity
patch alone still crashes at `zeMemOpenIpcHandle` on other dual-B70 hosts
([issue #8](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/8)):

1. `patches/patch_vllm_worker_affinity.py` (spawn-time per-worker `ZE_AFFINITY_MASK`).
2. The four oneCCL simple-threshold variables — Intel's workaround for
   non-P2P platforms ([intel/llm-scaler#594](https://github.com/intel/llm-scaler/issues/594)):

   ```bash
   -e CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=4294967296
   -e CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD=4294967296
   -e CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=4294967296
   -e CCL_SYCL_ALLTOALL_TMP_BUF=1
   ```

   plus Docker `--cap-add SYS_PTRACE --ipc=host`. Do **not** set
   `CCL_ZE_IPC_EXCHANGE` / `CCL_ATL_TRANSPORT` / `FI_PROVIDER` overrides —
   they select how IPC handles are exchanged, not whether device IPC is
   used, and some push oneCCL back into the failing path.

Full launch, root cause, verification logs, and the 60-second isolation
repro: [DUAL-B70-TP2.md](DUAL-B70-TP2.md).

Independent validation on four B70 cards confirmed the same contract scales
to TP4: TP2 and TP4 tool-calling both passed after applying the worker-affinity
patch and all four oneCCL settings. The same launches crashed during warmup
without that contract. PP4 tool-calling also passed without MTP; MTP with PP
was rejected separately by vLLM's `SupportsPP` validation. Evidence:
[issue #11](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/11#issuecomment-5507921002).

## Nemotron DFlash generation (2026-08-13)

```text
vllm/vllm-openai-xpu@sha256:1da0a95485455f08588c11080b9718992fd7d434c6a965d74654903a9d999c57
vLLM 0.26.1rc1.dev668+g3ee2df303
vllm-xpu-kernels 0.1.12.3
```

Runtime patches, in order: `patch_xpu_grouped_topk_native_v2.py`, then copy
`ssu-b70-b8w4/*.json` into the SSU config dir. That Python router change is
still required on this pinned `0.1.12.3` image. [vllm#52159](https://github.com/vllm-project/vllm/pull/52159)
was closed without merge; see Upstream status above.

Optional **source** kernel edit (needs a `vllm-xpu-kernels` rebuild, **not**
a local Docker tag): `patches/vllm-xpu-kernels/0001-zero-xe2-grouped-gemm-atomic.py`
([vllm-xpu-kernels#524](https://github.com/vllm-project/vllm-xpu-kernels/pull/524),
still open). Temperature-0 graph-replay determinism. Do **not** apply
`0002-muse-paged-decode-tuple.py`: that tuple is already on kernels `main`
via [vllm-xpu-kernels#526](https://github.com/vllm-project/vllm-xpu-kernels/pull/526).

Models: `SergiioB/Nemotron-3.5-Lightning-30B-A3B-GPTQ-INT4-G64-sym` +
`SergiioB/Nemotron-3.5-Lightning-30B-A3B-DFlash-BF16`.
Launcher: `benchmarks/nemotron35-30a3/launch-nemotron-dflash.sh`.
Recipe: `docs/nemotron35-30a3/NEMOTRON-DFLASH-B70.md`.
Do **not** apply `patch_mtp_nightly.py` / `patch_mtp_boundary.py` to this
generation (those are Qwen3.6 MTP).

## Current supported recipe (Qwen3.6 Pi matrix)

Use this exact public image:

```text
vllm/vllm-openai-xpu@sha256:2c427ef477da092eb6f2cdbbbd24950b5fa171565b916db69d4c7bb10e68ca97
```

Observed version inside the image:

```text
vLLM 0.26.1rc1.dev457+gc810e5ee9.xpu
vllm-xpu-kernels 0.1.12
```

PyPI published `vllm-xpu-kernels 0.1.12.2` on August 5, 2026. That newer patch
wheel has not been measured in this recipe. The current tables are specifically
`0.1.12` results from the pinned image; changing the wheel creates a new
comparison generation.

Verify package metadata inside a running container:

```bash
sudo docker exec b70-mtp2-cache-on python -c \
  "import importlib.metadata as m; print(m.version('vllm')); print(m.version('vllm-xpu-kernels'))"
```

Use one of these models:

```text
MoE:    llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GPTQ-Int4
Dense:  llmfan46/Qwen3.6-27B-uncensored-heretic-v2-Native-MTP-Preserved-GPTQ-Int4
```

The local model directory must contain the preserved `mtp.*` tensors. The official `palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4` v2 now ships those draft weights in a separate `mtp.safetensors` (785 per-expert-split MTP keys) and was verified byte-exact on this stack; older snapshots of that repo lack the file and would fall back to no-spec.

**Dense 27B additional requirements (verified Run 29/31):** the same two patches
apply unchanged to the dense `Qwen3_5ForConditionalGeneration` (same shared
`qwen3_5_mtp.py` / `gdn_attn.py`). Dense launches MUST add
`--kv-cache-dtype fp8` (fp16 KV needs 9.5 GiB at 128K and does not fit) and use
`gpu-memory-utilization=0.88` for MTP4 (0.90 fills the card with spec buffers).
Use `benchmarks/qwen36-27/launch-dense27-128k-mode.sh` for the dense track; the MoE
launcher is `benchmarks/qwen36-35a3/launch-vllm-128k-mode.sh`.

Apply these patches in order:

| Order | File | Purpose |
|---:|---|---|
| 1 | `patches/patch_mtp_nightly.py` | Build the preserved BF16 MTP draft outside the target GPTQ quant config |
| 2 | `patches/patch_mtp_boundary.py` | Complete exact 128K when the final MTP4 group is shorter than five tokens |

Do not apply `patch_xpu_int4_moe_v4.py` or `patch_mtp_bf16_draft.py` to this nightly. Those files target the historical vLLM 0.21 stack and use different source anchors.

## Launch any tested mode

The generic launcher supports no-spec, MTP1, MTP2, and MTP4 with cache explicitly on or off:

```bash
git pull --ff-only
export MODEL_DIR=/path/to/Qwen3.6-35B-A3B-MTP-Preserved-GPTQ-Int4
bash benchmarks/qwen36-35a3/launch-vllm-128k-mode.sh "$MODEL_DIR" mtp2 on 8000
```

The launcher pins the image by digest, mounts both current patches, applies the BF16 MTP patch first and the exact-boundary patch second, sets `--max-model-len 131072`, and sets `--max-num-batched-tokens 8192`.

Follow startup:

```bash
sudo docker logs -f b70-mtp2-cache-on
```

Expected first lines include both:

```text
patched .../qwen3_5_mtp.py
patched .../gdn_attn.py
```

Check health after model load:

```bash
curl -f http://127.0.0.1:8000/health
```

Full model download, patch verification, all eight launch commands, the complete Docker command, and the matched benchmark command are in [`FULL-SETUP-COMMANDS.md`](FULL-SETUP-COMMANDS.md).

## Historical image warning

```text
intel/vllm:0.21.0-xpu-int4moe
```

was a local derived image used during the 2026-08-06 research campaign. It was not published to Docker Hub. A reader cannot pull it.

`intel/vllm:0.21.0-xpu` is not a drop-in replacement. The old cookbook patches expected changes present in the local derived image, so applying them to the public base tag can fail on missing source anchors or runtime APIs.

Historical files remain in this repo to preserve the evidence trail:

- `patches/patch_xpu_int4_moe_v4.py`
- `patches/patch_mtp_bf16_draft.py`
- `benchmarks/qwen36-35a3/launch-mtp-bf16draft.sh`

Do not use them for the current quick start.

## Exact 128K proof

The current two-patch path completed:

| Field | Value |
|---|---:|
| Exact prompt | 130,944 tokens |
| Requested/completed output | 128 / 128 tokens |
| Total sequence | 131,072 tokens |
| TTFT | 48.601 s |
| Client post-first rate | 96.87 tok/s |
| MTP acceptance | 72.31% |
| Prefix-cache hit delta | 0 |
| Free VRAM after load | 2,619 MiB |
| Logged KV capacity | 165,961 tokens |

`Client post-first rate` is not an engine-native timing field. It is `(completion_tokens - 1) / (request_end - first_token)`.

Full commands and real-world tables: [`REAL-WORLD-PI-BENCHMARKS.md`](REAL-WORLD-PI-BENCHMARKS.md).
