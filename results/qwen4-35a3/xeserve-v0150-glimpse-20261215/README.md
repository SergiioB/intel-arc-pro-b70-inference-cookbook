# Qwen4-35B-A3B agentic 262K route on xe-serve v0.15.0 + Glimpse v1 — Evidence Receipt (`2026-12-15`)

Contributed by [@mike1sa](https://github.com/mike1sa) (see [issue #140](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/140); upstream route doc merged as [SergiioB/xe-serve PR #158](https://github.com/SergiioB/xe-serve/pull/158), `docs/RECIPE-B70-AGENT-WORKLOAD.md`). Full tuning reports: [mike1sa/arc-b70-qwen-recipe](https://github.com/mike1sa/arc-b70-qwen-recipe) (`reports/qwen4-v0150-glimpse-2026-12-15.md`).

## Hardware & Software Pin

- **Hardware:** 1× Intel Arc Pro B70 32 GB (`bmg_g31`, `8086:e223`), ReBAR 32 GiB, 230 W cap, 2800 MHz pinned
- **Host:** Ryzen 7 1700X (16 threads), 15 GiB DDR4, btrfs `compress=zstd:3` over LUKS
- **OS / kernel / driver:** Arch Linux, glibc 2.44, kernel `6.18.57-2-lts`, `xe` driver, Level Zero 1.32.0
- **Engine:** [`SergiioB/xe-serve@v0.15.0`](https://github.com/SergiioB/xe-serve/releases/tag/v0.15.0) (commit `97d89f0dea4b`), kernel pack `xe-serve-kernels-v0.15.0.tar.gz` (SHA-256 `3a5bae0f…819ee`, full: `3a5bae0fa52f925b40afb34d8e6af26b38f257ddabcde42064ac0357b42819ee`; 32 modules / 93 required files)
- **Model:** `turboderp/Qwen4-35B-A3B-exl3` rev `daa9b5fc`, EXL3 **4.17 bpw** (`4.17bpw_h5_ng8`), 18.90 GiB on disk
- **PLE table:** `ngram_int8_row128.bin` (19.37 GiB) on a non-compressed btrfs extent, `--ngram-residency nvme` (`O_DIRECT`)
- **Drafter:** Glimpse v1 (block_size 8, 5 layers, H=2048), `--dflash-k 7`

## Launch (native, not containerized)

```bash
xe-serve serve \
  --model /path/to/Qwen4-35B-A3B-exl3-4.17 \
  --ngram-table /path/to/ngram_int8_row128.bin \
  --ngram-residency nvme \
  --max-concurrent 4 \
  --kv-quant int8 \
  --max-seq 262144 \
  --prefill-chunk 4096 \
  --prefill-layer-slice 2 \
  --dflash /path/to/Glimpse-Qwen4-35B-A3B \
  --dflash-k 7 \
  --host 127.0.0.1 --port 8000
# env: XE_GDN_SSTATE=bf16, XE_GDN_FUSED_M8=1
```

## Measured Results (single-stream, client post-first SSE decode, sampling T=1.0 / top_p 0.95 / top_k 20, n=5, salted cold prompts)

| Cell | Decode (tok/s) | Notes |
|---|---:|---|
| Prose | 161.3 | Domain-capped ~161; do not quote as ceiling |
| Code (median of n=7) | 354.0 | Every run > 290; best cell 437.9 |
| Math | 205.5 | High variance vs stock-DFlash arm (225.4); not claimed as a win |
| conc-4 aggregate | 248.4 | Aggregate, not per-stream |
| Traffic-weighted headline (xe-serve PR #158) | 151.7 single-stream median (+20.1% vs baseline) | 6-way concurrency: 46.7 tok/s per stream (+39% per-stream) |

- Glimpse v1 vs stock DFlash-2 on code: +8.9% (348.0 vs 319.6), matching the drafter author's +8.7% cross-domain figure.
- Full-context: `--max-seq 262144` on one card; depth-scaling tables in the contributor report §5.

## Claim boundary

- **Speed-only observation.** `spec_parity` is unmeasured on this stack: no drafted-vs-serial greedy identity run exists. Nothing here is a correctness, KLD, or task-quality claim; no release gate is claimed as passed.
- Self-reported (contributor-host); independent reproduction pending.

## Supersession

New generation on the qwen4-35a3 family. Supersedes nothing by rewrite; remains valid alongside `xeserve-v031-20261204` (v0.3.1 XeBit4) and `xeserve-v019-20261222` (v0.19.0 EXL3) receipts. A change to engine commit, kernel pack, model revision, PLE table, drafter, `--dflash-k`, KV precision, `--prefill-chunk`, or `--penalty-last-n` starts a new generation.
