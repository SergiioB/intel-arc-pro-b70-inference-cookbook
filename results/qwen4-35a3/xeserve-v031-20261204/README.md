# Qwen4-35B-A3B on `xe-serve v0.3.1` — Evidence Receipt (`2026-12-04`)

## Hardware & Software Pin

- **Hardware:** `1×` and `2× Intel Arc Pro B70` (32 GB, `bmg_g31`, 230 W cap)
- **Base model:** `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`)
- **Quantized artifact:** [`SergiioB/Qwen4-35B-A3B-XeBit4`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4) (`c68d85ede2c1c8040e779cd5d51037e5a95aa43c`, `20.08 GiB` safetensors, `1,702` tensors hashed) + `19.37 GiB` `ngram_int8_row128.bin` (optional half-size `9.54 GiB` `LM4` table: [`SergiioB/Qwen4-35B-A3B-PLE-Table`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE-Table))
- **Engine:** [`SergiioB/xe-serve@v0.3.1`](https://github.com/SergiioB/xe-serve/releases/tag/v0.3.1) (`c39b59e46ad609b0f6b6abf2098d22cf4ec77362`), kernel pack `xe-serve-kernels-v0.3.1.tar.gz` (SHA-256 `05b1e496f845b87b4e1616ff376eb748eefaf5cf9a7dbd42534ef16b3af58e06`, 0 register spills across 13/13 packs on `bmg_g21` & `bmg_g31` under both `ocloc 26.05` / `IGC 2.28.4` and `ocloc 26.44` / `IGC 2.43.9`)
- **Sampling:** Official normal sampling (`T=1.0, top_p=0.95, top_k=20`), `--prefill-chunk 2048`

## Measured Results

| Placement | Mode | Decode (`tok/s`) | Prefill (`tok/s`) | Notes |
|---|---|---:|---:|---|
| `1× B70` | Serial control (`--mtp-k 0`) | `143.1` | — | Official normal sampling (`T=1.0, top_p=0.95, top_k=20`), Wave 4 kernels (`+14.1%` vs `125.4`) |
| `1× B70` | Native MTP-1 (`--mtp-k 1`) | `186.1` | — | Official normal sampling (`+10.6%` vs `168.2`); sustained 4,415-tok HTML5 game gen `190.6 tok/s` (`node --check` 0 errors) |
| `1× B70` | `79,789`-tok 3-code NIAH (`26.05` AOT) | `162.3` | `4,576.2` | `3/3` exact code recall |
| `1× B70` | `79,789`-tok 3-code NIAH (`26.44` `--force-spirv`) | `165.1` | `4,465.9` | `3/3` exact code recall on newer runtime JIT path |
| `2× B70 (--tp 2)` | Serial control (`--mtp-k 0`) | `172.9` | — | Official normal sampling (`+16.4%` vs `148.5`), `D2` fused decode all-reduce |
| `2× B70 (--tp 2)` | Native MTP-1 (`--mtp-k 1`) | `236.8` | — | Official normal sampling (`+17.8%` vs `201.1`); sustained CLI game gen `241.9–246.6 tok/s` |
| `2× B70 (--tp 2)` | `16K` cold prefill (`T1` seq-parallel HC) | — | `6,578.0` | Bit-exact vs non-SP control (`16K` & odd `M=35`) |

## Determinism, Stability & Audit Verification

- **3× fresh-boot greedy determinism:** `3/3` identical (`first_tok=760`) on both `ocloc 26.05` AOT and `ocloc 26.44` `--force-spirv`.
- **Static stability gates (`tests/audit_static.py`):** 5/5 PASS (0 OpenCL macro self-shadowing issues, 285/285 OpenCL↔C++ kernel ABI arg counts verified, 0 `-Wall -Wextra -Wuninitialized` warnings, `bash -n install.sh` clean, 0 privacy leaks).
- **Live stability matrix (`1× B70` & `2× B70 TP=2`):**
  - Per-slot recorded Level Zero command lists (`--max-concurrent >= 2`): zero cross-slot contamination across concurrent and lone-decode handoffs.
  - Full-vocab top-K (`V=248,320`, `DNR-057`): thinking-ON completions terminate cleanly with `</think>` (`248,069`) and `<|im_end|>` (`248,046`) at both `T=0` and `T=1.0` in English and Spanish (`finish_reason=stop`).
  - HTTP/SSE hardening: `stop=["\n\n"]` applies only to visible `content`, `reasoning_effort="off"` works, unsupported `tools` fails closed with HTTP 400, mid-stream client disconnect cancels cleanly, 6/6 concurrent isolated slots pass.
  - Low-RAM NVMe (`--ngram-residency auto`, `~4.15 GiB` RSS) and `LM4` (`9.54 GiB`, `20.09 dB` SNR) residency verified live.
- **40-layer held-out quality vs BF16 (`Qwen/Qwen4-35B-A3B`):** `XeBit4` WT2 PPL `7.3060` (BF16 `7.3107`), WT2 KL `0.0708`, Top-1 `88.65%`; Code PPL `2.2096` (BF16 `2.1167`), Code KL `0.1375`, Top-1 `91.54%`.
