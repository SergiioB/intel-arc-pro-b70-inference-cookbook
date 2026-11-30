# Nanbeige4.3-33B HF-INT4-G16 v2 guarded result bundle

Start with [`SUMMARY.md`](SUMMARY.md). It is the human-readable, sanitized summary of the 2026-11-30 guarded Full-H GPTQ validation.

## Release-gate record for this publication slice

| Gate | Result | Evidence and boundary |
|---|---|---|
| R1 Delivery | Pass for the tested route | Out-of-tree `vllm-hf-int4-g16-xpu` plugin at pinned commit `f55e5472436e37b31b75999d81ead02e6737783c`, installed into the pinned stock vLLM XPU image; no engine fork is part of the measured route. |
| R2 Fail-closed loading | Not independently evidenced here | This bundle proves the exported tensor set, manifest, pack/unpack round trip, and native 364/364-module load. It does not republish negative-loading tests for unknown tensor types, unmatched sidecar keys, or kernel argument-count mismatches, so the catalog row stays provisional. |
| R3 Bit-exact controls | No output-identity claim | The route uses no drafter or speculation. Checkpoint publication is bit-verified at 1,199/1,199 tensor payloads plus 11/11 non-weight files, but no claim is made that quantized output is bit-identical to BF16 or another incumbent. |
| R4 Quality diff | Partial and not a clean pass | Offline causal KL and paired bootstrap CIs are published against RTN and BF16 references. The deterministic 26-item battery completed 20/26 with verbatim failure modes, but this slice does not publish a paired fixed/broken item diff against an incumbent route. |
| R5 Incumbent first | Not a speedup claim | The candidate served 364/364 modules on the native Xe2 backend with zero Triton fallbacks. The older 28.87 tok/s W4A16 row is disclosed only as a different-shape reference; this bundle publishes absolute new-generation measurements, not a same-shape speedup. |
| R6 Measurement | Pass for absolute depth measurements | n=3 model-card-sampling cells, fixed seed base, one session, exact prompt/output counts, per-cell timing, power, energy, frequency, and thermal telemetry. Greedy eval output is used for quality exactness only, not as a public speed rate. |
| R7 Stranger reproduction | Partial | Image digest, source model revision, plugin commit, launch shape, sampling, tensor manifest, verifier result, harness output, and sanitized receipts are public. The converter/calibration builder and full depth harness are not independently republished in this slice, so catalog evidence remains provisional. |
| R8 Claim boundary | Pass for scope | Claims are limited to Nanbeige4.3-33B HF-INT4-G16-GPTQ on one Intel Arc Pro B70. No B60, cross-hardware, MoE, general-format, final-answer-throughput, or clean-quality claim is made. |

Publication consequence: this is an absolute provisional measurement of a separate guarded generation. It is not a drop-in replacement route, not a speedup promotion, and not a clean task-quality pass.
