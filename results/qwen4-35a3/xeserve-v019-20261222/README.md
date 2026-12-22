# `xe-serve v0.19.0` on Intel Arc Pro B70 — Evidence Receipt (`2026-12-22`)

## Hardware & Software Pin

- **Hardware:** `1×` and `2× Intel Arc Pro B70` (`32 GB`, `bmg_g31`, `608 GB/s`)
- **Engine:** [`SergiioB/xe-serve@v0.19.0`](https://github.com/SergiioB/xe-serve/releases/tag/v0.19.0) (`95f4211944ab82eed246e0dc2c387ca5b0983136`), standalone C++20 / Level Zero across `11` model families (adds Day-0 LiquidAI `LFM3-1.7B` + `DFlash-2`)
- **Kernel pack:** `xe-serve-kernels-v0.19.0.tar.gz`, `47` modules (`38` required + `9` optional), `141` files (`47` `bmg_g21` + `47` `bmg_g31` + `47` `.spv`), `1,281` unique kernels, `0 B` register spill on both `bmg_g21` and `bmg_g31`, `0 / 47` Float64 `.spv`, SHA-256 `b2ced98dc736582aec7a0e07528d64bea842a2da56b3eec087e724fb8ff6af39`
- **Container image:** `ghcr.io/sergiiob/xe-serve:v0.19.0` (pinned Intel Compute Runtime `26.44.40734.8` + Level Zero `1.37.0`, non-root `xe` user, `+0.95 GiB` usable VRAM on `32 GB` B70 cards: `31.25` vs `30.3 GiB`)
- **Sampling & controls:** Every speed, VRAM, and TTFT figure below uses real model-card sampling (`T > 0`, `n=3` medians). Greedy (`T=0`) is used strictly for bit-exact speculative parity (`ndiff = 0` with `drafted > 0` verified). Capped runs on a larger card are labeled `VRAM-cap sim on B70`.

## Measured Results (`v0.18.0 -> v0.19.0`, Real Model-Card Sampling `T > 0`)

| Model & Quant | Placement | Mode & Sampling | Measured Result | Delta vs `v0.18.0` / Notes |
|---|---|---|---:|---|
| **Qwen4-35B-A3B** EXL3 `4.17` | `1× B70` | Serial / `1207` MTP-K2 (`T=1.0, P=0.95, K=20`) | **`133.74`** / **`189.47 tok/s`** | `+2.90%` serial (`129.98 -> 133.74`), `+1.75%` MTP-K2 (`186.21 -> 189.47`, `#394`, `ndiff = 0` greedy `128/128`, `drafted = 107`) |
| **Qwen4-35B-A3B** EXL3 `4.17` | `1× B70` | `C=8` `XE_KV_ZEROCOPY_PREFIX=1` (`~4K` shared prefix, `int8` KV) | **`0.20 GiB`** live KV / **`354.65 tok/s`** | Live KV `1.89 -> 0.20 GiB` (`-89.4%`), median TTFT `0.49 -> 0.40 s` (`-18.1%`), `8/8` exact |
| **Qwen4-35B-A3B** EXL3 `4.17` | `1× B70` | `--kv-resident` Host-RAM streaming INT8 KV (`15.1K` prompt, `#334`) | **`0.05 GiB`** KV VRAM / **`111.4 tok/s`** | KV VRAM `9.08 -> 0.05 GiB`, `ndiff = 0` |
| **Qwen3.8-Flash-Next 180B** EXL3 `2.50 bpw` | `1× B70` + `16 GB` RAM | 3-tier Union offload (`#400`, default ON) | **`70.53`** plain / **`87.06`** MTP-K3 / **`2,534.6`** `5.4K` prefill | `2.18×` plain (`32.36 -> 70.53`), `2.21×` MTP-K3 (`39.35 -> 87.06`), `5.45×` `5.4K` prefill (`465.1 -> 2,534.6`, up to `11.90×` short), `ndiff = 0`. `VRAM-cap sim on B70` (`35B` at `11.2 GiB`): `1.16×–1.48×` decode / `2.20×–6.85×` prefill (`ndiff = 0`) |
| **Cascade-3 / NemotronH 30B** XeBit4 | `1× B70` | INT8 DPAS prefill + `C=8` (`T=1.0, P=0.95, K=0`, `#396`) | **`16,381`** `4K` / **`14,121`** `16K` / **`361.07`** `C=8` | `2.18×` `4K` prefill (`7,512 -> 16,381`), `2.07×` `16K` (`6,816 -> 14,121`), `2.89×` `C=8` vs `125.11` `C=1` (`0.177 s` TTFT, `8/8` exact) |
| **Muse Glimmer 1.5 30B** EXL3 | `1× B70` | `DFlash-2 K=11` / `C=16` (`T=1.0, P=0.95, K=64`) | **`66.36`** DFlash-2 / **`344.65`** `C=16` | `1.89×` vs `35.11` plain (`ndiff = 0` greedy `128/128`, `drafted = 412`); `9.82×` at `C=16`. Opt-in `XE_MUSE_KV_ZEROCOPY=1` (`C=8`, `3.9K` prefix): KV `2.03 -> 1.31 GiB` (`-35.5%`), TTFT `20.89 -> 12.02 s` (`-42.5%`) |
| **NemoChonk Nano 95B** EXL3 `3.12 bpw` | `2× B70 --tp 2` | `4K` prefill / MTP-K2 / serial (`T=1.0, P=0.95, K=0`, `#399`, `#406`) | **`6,681`** `4K` / **`127.39`** MTP-K2 / **`115.83`** serial | `+72.2%` `4K` prefill (`3,879 -> 6,681`), `+52.4%` `4K` MTP-K2 (`83.6 -> 127.39`, `136.09` short), `+7.36%` serial (`107.89 -> 115.83`). `1× B70` opt-in `--dflash2` (`#402`): `101.08 tok/s` (`+19.4%` vs `84.66` MTP-K2, `ndiff = 0`) |
| **NemoChonk Nano 95B** MXFP4 | `2× B70 --tp 2` | `C=16` / `C=1` serial (`T=1.0, P=0.95, K=0`, `#368`, `#397`, `#406`) | **`244.75`** `C=16` / **`107.51`** serial | `2.70×` `C=16` (`16/16` exact); `+5.14%` `C=1` serial from `#406` |
| **LiquidAI LFM3-1.7B** BF16 + `DFlash-2` | `1× B70` | Day-0 11th family (`T=0.1, K=50, rep=1.1`, `#385`) | **`20,429.9`** `4K` / **`182.16`** DFlash-2 | `1.35×` decode (`134.87 -> 182.16 tok/s`) in `4.14 GiB` VRAM (`ndiff = 0` greedy `128/128`, `drafted = 450`) |
| **Gemma-4 12B** XeBit4 | `1× B70` | `32K` DFlash (`#283`) | **`63.76 tok/s`** | `+13.4%` (`56.21 -> 63.76 tok/s`, `0` extra VRAM) |

## Verification & Claim Boundaries

- **Static & parity gates:** `tests/audit_static.py` PASS (`0` unsynced DMA, `0` leaks, `0` unguarded hot-path syncs); `tests/test_engine_parity_matrix.py` PASS (`11 engines × 7 contracts`, `0` regressions, `2` explicit waivers: `lfm3` EXL3, `inkling2` tool-calling).
- **Hardware scope:** Native `1×` and `2× Intel Arc Pro B70` (`32 GB`, `608 GB/s`, Linux Level Zero). Native `B570`, `B580`, `Pro B50`, and `Pro B60` receipts for new `v0.19.0` paths are not claimed here; capped runs are explicitly labeled `VRAM-cap sim on B70`.
- **Historical continuity:** Supersedes [`xeserve-v031-20261204/README.md`](../xeserve-v031-20261204/README.md), which remains immutable as the `2026-12-04` `xe-serve v0.3.1` XeBit4 receipt.
