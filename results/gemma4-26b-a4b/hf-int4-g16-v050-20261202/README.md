# Gemma-4-26B-A4B-it HF-INT4-G16 with `vllm-hf-int4-g16-xpu@v0.5.0` (compressed KV cache) result bundle

Start with [`SUMMARY.md`](SUMMARY.md). It is the sanitized summary of the 2026-12-02 compressed-KV campaign on one Intel Arc Pro B70 (230 W): BF16 KV against `turboquant_k8v4` and `turboquant_4bit_nc` with the plugin's Xe2 TurboQuant attention backend. It adds a KV-cache generation on top of [`hf-int4-g16-v2-20261201`](../hf-int4-g16-v2-20261201/README.md) (same checkpoint, `v0.4.1`, model-card sampling). Do not mix the greedy rates here with that generation's sampled rates.

## Release-gate record for this publication slice

| Gate | Result | Evidence and boundary |
|---|---|---|
| R1 Delivery | Pass | Out-of-tree `vllm-hf-int4-g16-xpu` v0.5.0 (release tag pending; campaign tree base `a10410267b1ecf008fafffe98bcd05216fa6cb1d`, diff SHA-256 in `arms_sanitized.json`), installed with `--no-deps` on stock `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7`. No engine fork, no vLLM patch on one card. |
| R2 Fail-closed loading | Pass | Full GPU test suite of the release tree on one B70 in the pinned image: `1064 passed, 1 skipped, 0 failed`. Checkpoint tensors checked against the published manifest: `35,923/35,923`. |
| R3 Bit-exact controls | Pass for scope | Release-tree boots equal the campaign boots at every scored position (`F1` = `G1`, `F4` = `G3`, 32,616 positions each). A warm compile cache now measures the requested `HF_INT4_G16_MODE` (`F2` = `F3`, ≠ `F1`). |
| R4 Quality diff | Pass with disclosed flips | Served PPL at cached positions: `k8v4` −0.33% [−1.10%, +0.44%], `4bit_nc` −0.01% [−0.72%, +0.71%] against BF16 KV. Battery: BF16 20/26, `k8v4` 19/26 (2 broken, 1 fixed, McNemar p = 1), `4bit_nc` 18/26 (2 broken); every broken item keeps the exact tool call; logprob top-1 8/8. The BF16 arm runs vLLM's `TRITON_ATTN`, so the diff covers KV format and attention backend together. |
| R5 Incumbent first | Pass | Same-session BF16-KV control on the same image, plugin tree, checkpoint, card and power cap. |
| R6 Measurement | Pass with a note | One B70 at 230 W, one request, greedy, 256 output tokens, `n=3` medians (long-context `n=1`), prefix cache off, own compile cache per arm. Arms started after 15:04 (battery, repeats, release-tree checks) ran while an unrelated vLLM server was resident on the other card; the release-tree rerun matched the earlier rates within 0.3%. |
| R7 Stranger reproduction | Partial | Public: plugin source and tree diff hash, image digest, checkpoint revision with tensor manifest, harness ([`b70-hf-int4-g16-live-arms.py`](../../../benchmarks/b70-hf-int4-g16-live-arms.py)), paired PPL script, battery file. The PPL corpus file is not published (SHA-256 in `SUMMARY.md`); a stranger rebuilds it with the plugin's corpus builder. No independent reproduction yet. |
| R8 Claim boundary | Pass | One B70, `--tensor-parallel-size 1`, greedy rates (`exactness-only`), contexts to 262,016 tokens with `k8v4`. Compressed KV holds fewer tokens than BF16 on this model (`DNR-051`). No multi-card claim. |

Publication consequence: the records stay `provisional` until an independent reproduction is logged.
