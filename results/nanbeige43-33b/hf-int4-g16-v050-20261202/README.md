# Nanbeige4.3-33B HF-INT4-G16 with `vllm-hf-int4-g16-xpu@v0.5.0` (compressed KV cache) result bundle

Start with [`SUMMARY.md`](SUMMARY.md). It is the sanitized summary of the 2026-12-02 compressed-KV campaign on one Intel Arc Pro B70 (230 W): BF16 KV against `turboquant_k8v4` and `turboquant_4bit_nc` with the plugin's Xe2 TurboQuant attention backend. It adds a KV-cache generation for the checkpoint published in [`hf-int4-g16-v2-20261130`](../hf-int4-g16-v2-20261130/SUMMARY.md); the checkpoint revision used here is `51a0a85` (tensors identical to the manifest).

## Release-gate record for this publication slice

| Gate | Result | Evidence and boundary |
|---|---|---|
| R1 Delivery | Pass | Out-of-tree `vllm-hf-int4-g16-xpu` v0.5.0 (release tag pending; campaign tree base `a10410267b1ecf008fafffe98bcd05216fa6cb1d`, diff SHA-256 in `arms_sanitized.json`), installed with `--no-deps` on stock `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7`. No engine fork, no vLLM patch on one card. |
| R2 Fail-closed loading | Pass | Full GPU test suite of the release tree on one B70 in the pinned image: `1064 passed, 1 skipped, 0 failed`. Checkpoint tensors checked against the published manifest: `1,199/1,199`. |
| R3 Bit-exact controls | Partial | Five of six compressed-KV boots equal BF16 on every position that never reads the cache; one `k8v4` boot (`N2`) differs everywhere from its repeat (`ND2`), cause unexplained (`DNR-053`). |
| R4 Quality diff | Pass for `k8v4` and rotated `4bit_nc` | Served PPL at cached positions against BF16 KV: `k8v4` +0.16% and +0.01% (two boots, CIs include 0), rotated `4bit_nc` +0.26% [−0.16%, +0.68%]. Unrotated `4bit_nc` (+1.14% upper bound) and vLLM's own `4bit_nc` backend (+1.01%) fail the 1% gate. Battery: BF16 21/26, `k8v4` 20/26 (1 broken: `1,330.12` against a required `1330.12`), `4bit_nc` 21/26. |
| R5 Incumbent first | Pass | Same-session BF16-KV control on the same image, plugin tree, checkpoint, card and power cap. |
| R6 Measurement | Pass with a note | One B70 at 230 W, one request, greedy, 256 output tokens, `n=3` medians (long-context `n=1`), prefix cache off, own compile cache per arm. Arms started after 15:04 (battery, repeats, release-tree checks) ran while an unrelated vLLM server was resident on the other card; the release-tree rerun matched the earlier rates within 0.3%. |
| R7 Stranger reproduction | Partial | Public: plugin source and tree diff hash, image digest, checkpoint revision with tensor manifest, harness ([`b70-hf-int4-g16-live-arms.py`](../../../benchmarks/b70-hf-int4-g16-live-arms.py)), paired PPL script, battery file. The PPL corpus file is not published (SHA-256 in `SUMMARY.md`); a stranger rebuilds it with the plugin's corpus builder. No independent reproduction yet. |
| R8 Claim boundary | Pass | One B70, `--tensor-parallel-size 1`, greedy rates (`exactness-only`), BF16 reference at a 16K maximum (BF16 does not fit 32K), `4bit_nc` to 65,536. No multi-card claim. |

Publication consequence: the records stay `provisional` until an independent reproduction is logged.
