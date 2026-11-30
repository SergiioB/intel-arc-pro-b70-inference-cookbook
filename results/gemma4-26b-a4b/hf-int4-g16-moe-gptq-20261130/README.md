# Gemma-4-26B-A4B-it MoE Full-H GPTQ result bundle

Start with [`SUMMARY.md`](SUMMARY.md). It is the human-readable, sanitized summary of the 2026-11-30 MoE Full-H GPTQ export and its validation on one Intel Arc Pro B70.

## Release-gate record for this publication slice

| Gate | Result | Evidence and boundary |
|---|---|---|
| R1 Delivery | Partial | Out-of-tree `hf_int4_g16_xpu` plugin on the pinned stock vLLM XPU image; the MoE expert path is a plugin change, not an engine fork. The plugin copy that produced and served the artifact is an unpublished staging tree, so the R1 pin rests on the image digest, and the row stays provisional. |
| R2 Fail-closed loading | Partial, not re-published here | The exported tensor set is bit-verified (35,923/35,923 payloads, 10/10 non-weight files) and the server verifies module coverage before the first forward pass. The negative-loading tests for unknown tensor types, unused sidecar keys, and kernel argument-count mismatch are not republished in this slice. |
| R3 Bit-exact controls | Not applicable, no identity claim | The route carries no drafter, so there is no drafted-versus-serial pair. Checkpoint publication is bit-verified; no claim is made that the quantized model reproduces BF16 logits, another quantization, or another engine. |
| R4 Quality diff | Partial and not a clean pass | Offline causal KL with paired block-bootstrap CIs on three domains, plus a 26-item deterministic battery with verbatim failures. There is no per-item fixed/broken diff against an incumbent route and no logit drift against a reference on a fixed token set, so this slice does not satisfy R4(b) and R4(c) together. |
| R5 Incumbent first | Pass for the comparison it makes | The KL comparison runs RTN W4A16 and BF16 in the same job on the same corpus with the same seeds, and the server reports `backend=native` for all 205 linear modules and 30 expert namespaces with zero plugin Triton fallbacks. The attention backend is `TRITON_ATTN` by engine selection for heterogeneous head dimensions, disclosed in `SUMMARY.md`. |
| R6 Measurement | Partial | n=3 depth cells with per-request energy and temperature, declared sampling, and medians only. Not met: the live window overlapped one niced CPU core and short container runs on the host, the disclosure is published, and there is no interleaved base/candidate/base pairing because this slice publishes an absolute measurement rather than a comparison rate. |
| R7 Stranger reproduction | Partial | Base model and revision pinned, image pinned by digest, export inventory published, per-tensor verification published, launch shape published, harness output published. The converter's `--min-expert-tokens` flow and the calibration-corpus builder are not independently republished here. |
| R8 Claim boundary | Pass for scope | Claims are limited to `google/gemma-4-26B-A4B-it` in `hf_int4_g16/2` on one Intel Arc Pro B70. No second dense family, no B60, no cross-hardware, and no general-format claim is made from this row. |

Publication consequence: this is a provisional first-MoE generation. It establishes the offline KL advantage over RTN, the bit-verified export, and native serving coverage. It does not establish task quality, served-equals-simulated quality, or a speed ranking, and the served-versus-offline PPL parity gate fails with an unexplained cause.
