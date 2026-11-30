# Qwen3.8-27B optimized drafter result bundle

Start with [`SUMMARY.md`](SUMMARY.md). It is the human-readable, sanitized summary of the 2026-11-30 draft-head and DFlash2-body sweep on one Intel Arc Pro B70.

## Release-gate record for this publication slice

| Gate | Result | Evidence and boundary |
|---|---|---|
| R1 Delivery | Partial | Out-of-tree `hf-int4-g16-xpu` plugin installed into the pinned stock vLLM XPU image; no engine fork is part of the measured route. The plugin copy that ran is an unpublished 0.3.0 working tree plus the Wave-8 draft-head patch, so the R1 pin is the image digest, not a published plugin tag. |
| R2 Fail-closed loading | Partial, not re-published here | The draft head is validated on attach: full-head fingerprint, reduced-row fingerprint, `id_map` against live rows and the vocabulary file, positive finite `d_row`, pack length, Hadamard seed, tensor-parallel width, and method/model-class mismatch all raise. The negative-test receipt is not republished in this slice, so the catalog row stays provisional. |
| R3 Bit-exact controls | Pass at 0 / 8K / 32K, unmeasured at 128K | Greedy drafted-versus-serial visible-content and reasoning SHA-256 matched in 3 of 3 paired cells at identical server flags. Depth 128K has no pair. No drafted-versus-serial claim is made for the DFlash2, MTP3, MTP4, or MTP5 arms. |
| R4 Quality diff | Partial | A same-session 26-item paired diff (TensorFold Route A versus stock) with per-item pass states and verbatim mismatches is published: 18/26 to 19/26, zero broken IDs, one fixed ID. Neither arm returns logprobs, so there is no logit drift, and the harness verdict is `pass: false` on missing logprob probes. No task battery was run on the drafted arms themselves. |
| R5 Incumbent first | Pass | Both incumbents ran in the same session at identical flags: the `c-mtp2` control (56.60 tok/s at 0K) and a serial greedy arm (31.43 tok/s at 0K). No degraded or fallback incumbent was used for the comparison, and the plugin reported `backend=native`. |
| R6 Measurement | Pass for the stated shape | Quiet-host gate enforced per cell, n=3 medians, per-cell TTFT, card power, energy, frequency and thermal telemetry, model-card sampling for public rates, greedy cells labeled exactness-only. One DFlash2 cell failed the quiet gate and is excluded from its median, with the row published. |
| R7 Stranger reproduction | Partial | Image pinned by digest, target model and revision pinned, both draft artifacts published with SHA-256 and byte counts, every launch rung and return code published, harness output and prompt sets published. The draft-head builder and the campaign harness are not independently republished in this slice. |
| R8 Claim boundary | Pass for scope | Claims are limited to `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` on one Intel Arc Pro B70 at 230 W. No B60, cross-hardware, other-family, or finished-answer-throughput claim is made. |

Publication consequence: the `cint4-mtp2` row is an absolute provisional measurement that is tied with its own control on speed and ahead on draft-step capacity; the DFlash2 rows are capacity-first observations; the BF16 DFlash2 arms are a closed arm, because they cannot allocate KV cache in this launch shape.
