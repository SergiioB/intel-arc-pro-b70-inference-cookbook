# eval-diff: quality diff and checkpoint verification

Two stdlib-only, CPU-only tools. They back release gates R4 (quality diff) and R7 (stranger
reproduction) in [`docs/BENCHMARK-FORMAT.md`](../../docs/BENCHMARK-FORMAT.md#release-gates).
Python 3.11+, no `pip install`.

| Tool | Gate | What it proves |
|---|---|---|
| `eval_diff_and_tools.py` | R4 | Per-item exact answers, a structured tool-call round trip, and logprob drift between two OpenAI-compatible endpoints |
| `verify_public_hf_checkpoint.py` | R7 | Every tensor of a downloaded safetensors checkpoint matches a published SHA-256 manifest |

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
- `diff` exits 0 when the candidate passes and 1 when it fails closed on a regression or on
  `--max-mean-kl`. `--no-fail` writes the reports and always exits 0.
- `diff_report.md` lists every fixed item, every broken item, and the verbatim outputs that
  differ. `diff_report.json` carries the exact paired McNemar p-value and the mean top-k KL
  surrogate. Publish both with the claim.

## 2. Verify a downloaded checkpoint (all 2,191 tensors)

Download the checkpoint and `tensor_sha256_manifest.json` from the model repository, then:

```bash
python3 tools/eval-diff/verify_public_hf_checkpoint.py \
  --manifest tensor_sha256_manifest.json \
  --checkpoint-dir ./Qwen3.8-27B-HF-INT4-G16-GPTQ
```

Exit 0 and `PASS: 2191/2191 tensor payloads match bit-for-bit` mean each tensor name appears once
and its dtype, shape, element count, payload length, and raw payload SHA-256 equal the manifest.
Exit 1 lists the first 100 mismatches. Exit 2 means the manifest schema or a file could not be
read. The check ignores shard boundaries, so the public 7-shard upload verifies against the
manifest built from the pre-repack per-layer files.

The check reads the full 19.8 GB payload once, so it is disk-bound.

## 3. Test the tools

```bash
python3 -m unittest discover -s tools/eval-diff
```

The tests start a local mock OpenAI server on loopback. They need no GPU and no network.
