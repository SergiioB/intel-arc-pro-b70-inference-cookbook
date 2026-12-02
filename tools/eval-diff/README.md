# eval-diff: quality diff and checkpoint verification

Two stdlib-only, CPU-only tools. They back release gates R4 (quality diff) and R7 (stranger
reproduction) in [`docs/BENCHMARK-FORMAT.md`](../../docs/BENCHMARK-FORMAT.md#release-gates).
Python 3.11+, no `pip install`.

| Tool | Gate | What it proves |
|---|---|---|
| `eval_diff_and_tools.py` | R4 | Per-item exact answers, a structured tool-call round trip, and logprob drift between two OpenAI-compatible endpoints |
| `verify_public_hf_checkpoint.py` | R7 | Every tensor and every non-weight file of a downloaded safetensors checkpoint matches a published SHA-256 manifest |
| `eval_diff_and_tools_greedy_nothink.py` | R4 | The same 26 items at schema `eval-diff-and-tools/1`, with `enable_thinking: false` sent in greedy mode, lenient key order on one multi-turn JSON item, and no strict-JSON parsing. Used by the `vllm-hf-int4-g16-xpu` v0.5.0 KV-cache diffs; kept frozen to reproduce them. It lacks the main script's hardening: `diff` does not refuse unpaired runs (different seed, sampling or battery), KL is not limited to shared probes, and the code items run `exec()` in-process without the subprocess sandbox. Run it only on outputs you trust, and check pairing yourself. Compare its results only with runs of the same file (SHA-256 `904b7aaf41afaac67d98771740c2c3610ed397d21863a5413817b1078a923f89`) |

## 1. Diff two endpoints (exactness, tool calling, logprob drift)

Serve the reference route and the candidate route (one at a time, same prompts, same seed), then
run the battery against each and diff the two result files.

```bash
python3 tools/eval-diff/eval_diff_and_tools.py run \
  --base-url http://localhost:8000/v1 --model REFERENCE_MODEL_NAME \
  --out reference.json --seed 4242 --sampling-mode greedy

python3 tools/eval-diff/eval_diff_and_tools.py run \
  --base-url http://localhost:8000/v1 --model CANDIDATE_MODEL_NAME \
  --out candidate.json --seed 4242 --sampling-mode greedy

python3 tools/eval-diff/eval_diff_and_tools.py diff \
  --baseline reference.json --candidate candidate.json \
  --out-json diff_report.json --out-md diff_report.md --max-mean-kl 0.05
```

- `--sampling-mode` is `greedy`, `card-thinking`, or `card-nothink`. Use `greedy` for exactness and
  drift checks. A speed number published from a greedy run must carry `sampling.use =
  "exactness-only"` in its catalog record (`scripts/check-release-gates.py`).
- Set `--api-key` or `OPENAI_API_KEY` when the endpoint needs a bearer token.
- `diff` refuses unpaired inputs: schema version, seed, sampling mode, sampling parameters,
  and `battery_sha256` must match. Stochastic sampling modes must be aggregated before diffing;
  a single stochastic run is not accepted as a paired exactness verdict. It exits 2 for unpaired
  inputs, 0 when the candidate passes, and 1 when it fails closed on a regression, invalid or
  undefined logprob rows, missing probes, or `--max-mean-kl`. When no KL threshold is supplied the
  verdict explicitly reports `"kl_gate": "disabled"`. `--no-fail` writes the reports and always
  exits 0.
- JSON grading is type-strict: `true` is not `1`, duplicate object keys and non-finite
  `NaN`/`Infinity` are rejected, and ordered JSON checks compare object key order where the prompt
  demands it. Candidate Python is AST-filtered (including all private/dunder attribute traversal)
  and executed in a `python -I` subprocess with CPU/address-space rlimits and a wall-clock timeout.
- Top-k logprob KL is exact after renormalizing over the intersection of captured tokens. It does
  not invent an epsilon floor for absent tokens. Uncaptured tail mass, one-sided captured mass, and
  visible total variation are disclosed separately, and each probe stops at the first sampled-token
  divergence because later positions have different prefixes.
- `diff_report.md` lists every fixed item, every broken item, and the verbatim outputs that
  differ. `diff_report.json` carries the exact paired McNemar p-value and the mean shared-support
  top-k KL surrogate. Publish both with the claim.

## 2. Verify a downloaded checkpoint (all 2,191 tensors)

Download the checkpoint and `tensor_sha256_manifest.json` from the model repository, then:

```bash
python3 tools/eval-diff/verify_public_hf_checkpoint.py \
  --manifest tensor_sha256_manifest.json \
  --checkpoint-dir ./Qwen3.8-27B-HF-INT4-G16-GPTQ
```

Exit 0 and `PASS: 2191/2191 tensor payloads and 15/15 non-weight files match bit-for-bit` mean
each tensor name appears once and its dtype, shape, element count, payload length, and raw payload
SHA-256 equal the schema `hf_int4_g16_tensor_sha256/1` manifest, and every non-weight file covered
by the manifest (`config.json`, tokenizer files, chat template, index, metadata, license, and
related files) also matches byte-for-byte. Exit 1 lists the first 100 mismatches. Exit 2 means the
manifest schema or a file could not be read. Missing or incomplete non-weight `files` coverage
fails closed. Shard names containing `/` or `..` are rejected, so an index cannot redirect the
verifier outside the checkpoint directory. The check ignores shard ordering, so the public 7-shard
upload verifies against the manifest built from the pre-repack per-layer files.

The check reads the full 19.8 GB payload once, so it is disk-bound.

## 3. Test the tools

```bash
python3 -m unittest discover -s tools/eval-diff
```

The tests start a local mock OpenAI server on loopback. They need no GPU and no network.
