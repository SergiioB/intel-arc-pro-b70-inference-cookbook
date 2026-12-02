#!/usr/bin/env python3
"""Paired served-PPL comparison between arms of one model (same rows, same positions).

usage: b70-paired-served-ppl.py <arms_dir> <reference_arm> [arm ...]
For each arm and domain: PPL, relative PPL change vs the reference, mean per-token NLL
difference (nats) with a 95% block-bootstrap CI (32-token blocks, 2,000 resamples, seed 0).
Reads <arms_dir>/<arm>.json written by b70-hf-int4-g16-live-arms.py (per-token NLL kept).
Prints one text line per arm and domain, then the whole result as JSON on the last line.
"""
import json, math, random, sys
from pathlib import Path


# long4k rows are 4,096 tokens scored from position 512 (3,584 scored tokens per row).  The server
# prefills in 2,048-token chunks, so only positions >= 2,048 attend over KV read back from the cache;
# earlier positions see fresh K/V and cannot show a KV-cache effect.  long4k_cached keeps just those.
ROW, FIRST, CHUNK = 4096, 512, 2048


def load(d, arm):
    ppl = json.loads((Path(d) / f"{arm}.json").read_text())["ppl"]
    if "long4k" in ppl:
        nll, per = ppl["long4k"]["nll"], ROW - FIRST
        assert len(nll) % per == 0, len(nll)
        sub = [x for i in range(0, len(nll), per) for x in nll[i + CHUNK - FIRST:i + per]]
        ppl["long4k_cached"] = {"ppl": math.exp(sum(sub) / len(sub)), "nll": sub}
    return ppl


def boot_ci(diff, block=32, n=2000, seed=0):
    blocks = [diff[i:i + block] for i in range(0, len(diff), block)]
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        s = c = 0.0
        for _ in blocks:
            b = blocks[rng.randrange(len(blocks))]
            s += sum(b); c += len(b)
        means.append(s / c)
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    d, ref, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
    r = load(d, ref)
    out = {"reference": ref, "arms": {}}
    for arm in arms:
        a = load(d, arm)
        out["arms"][arm] = {}
        for dom in ("wt2", "code", "long4k", "long4k_cached"):
            if dom not in a or dom not in r:
                continue
            x, y = a[dom]["nll"], r[dom]["nll"]
            assert len(x) == len(y), (arm, dom, len(x), len(y))
            diff = [p - q for p, q in zip(x, y)]
            mean = sum(diff) / len(diff)
            lo, hi = boot_ci(diff)
            rel = a[dom]["ppl"] / r[dom]["ppl"] - 1
            out["arms"][arm][dom] = {"ppl": round(a[dom]["ppl"], 5), "ref_ppl": round(r[dom]["ppl"], 5),
                                     "rel_ppl": round(rel, 6), "mean_dnll": round(mean, 6),
                                     "ci95": [round(lo, 6), round(hi, 6)], "n_tokens": len(diff)}
            print(f"{arm:24s} {dom:7s} ppl {a[dom]['ppl']:9.5f} vs {r[dom]['ppl']:9.5f} "
                  f"({rel:+.3%})  dNLL {mean:+.5f} [{lo:+.5f}, {hi:+.5f}]  n={len(diff)}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
