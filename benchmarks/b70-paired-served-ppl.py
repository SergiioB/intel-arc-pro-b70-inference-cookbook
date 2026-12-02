#!/usr/bin/env python3
"""Paired served-PPL comparison between arms of one model (same rows, same positions).

usage: b70-paired-served-ppl.py <arms_dir> <reference_arm> [arm ...]
An arm written as <arm>@ppl2 reads that arm's second PPL pass from the same boot.
For each arm and domain: PPL, relative PPL change vs the reference, mean per-token NLL
difference (nats) with a 95% block-bootstrap CI (32-token blocks, 2,000 resamples, seed 0).
Reads <arms_dir>/<arm>.json written by b70-hf-int4-g16-live-arms.py (per-token NLL kept).
Prints one text line per arm and domain, then the whole result as JSON on the last line.
The JSON also records position identity, so bit-equality claims can be checked from the record:
per domain, how many positions differ from the reference (for long4k, how many of those never read
the cache, and the first differing scored index), and per arm the SHA-256 of its per-position NLL
(float64 little-endian, wt2 then code then long4k). The harness stores NLL rounded to 1e-5 nats, so
"identical" means identical at that resolution.
"""
import hashlib, json, math, random, struct, sys
from pathlib import Path


# long4k rows are 4,096 tokens scored from position 512 (3,584 scored tokens per row).  The server
# prefills in 2,048-token chunks, so only positions >= 2,048 attend over KV read back from the cache;
# earlier positions see fresh K/V and cannot show a KV-cache effect.  long4k_cached keeps just those.
ROW, FIRST, CHUNK = 4096, 512, 2048
DOMAINS = ("wt2", "code", "long4k")


def load(d, arm):
    name, at, key = arm.partition("@")
    if at and not key:
        raise ValueError(f"{arm}: name the pass after '@' (e.g. @ppl2)")
    ppl = json.loads((Path(d) / f"{name}.json").read_text())[key or "ppl"]
    missing = [dom for dom in DOMAINS if not ppl.get(dom, {}).get("nll")]
    if missing:
        raise ValueError(f"{arm}: no per-token NLL for {missing}")
    nll, per = ppl["long4k"]["nll"], ROW - FIRST
    if len(nll) % per:
        raise ValueError(f"{arm}: long4k has {len(nll)} scored tokens, not a multiple of {per}")
    sub = [x for i in range(0, len(nll), per) for x in nll[i + CHUNK - FIRST:i + per]]
    ppl["long4k_cached"] = {"ppl": math.exp(sum(sub) / len(sub)), "nll": sub}
    return ppl


def nll_sha256(ppl):
    vals = [v for dom in ("wt2", "code", "long4k") if dom in ppl for v in ppl[dom]["nll"]]
    return hashlib.sha256(struct.pack(f"<{len(vals)}d", *vals)).hexdigest()


def identity(dom, x, y):
    idx = [i for i, (p, q) in enumerate(zip(x, y)) if p != q]
    out = {"positions_differing": len(idx), "positions": len(x)}
    if dom == "long4k":
        out["uncached_positions_differing"] = sum(1 for i in idx if i % (ROW - FIRST) < CHUNK - FIRST)
        out["first_differing_index"] = idx[0] if idx else None
    return out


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
    if len(sys.argv) < 3:
        sys.exit("usage: b70-paired-served-ppl.py <arms_dir> <reference_arm> [arm ...]")
    d, ref, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
    r = load(d, ref)
    out = {"reference": ref, "reference_nll_sha256": nll_sha256(r), "arms": {}, "nll_sha256": {}}
    for arm in arms:
        a = load(d, arm)
        out["arms"][arm] = {}
        out["nll_sha256"][arm] = nll_sha256(a)
        for dom in ("wt2", "code", "long4k", "long4k_cached"):
            x, y = a[dom]["nll"], r[dom]["nll"]
            if len(x) != len(y):
                raise ValueError(f"{arm} {dom}: {len(x)} scored tokens against {len(y)} in {ref}")
            diff = [p - q for p, q in zip(x, y)]
            mean = sum(diff) / len(diff)
            lo, hi = boot_ci(diff)
            rel = a[dom]["ppl"] / r[dom]["ppl"] - 1
            out["arms"][arm][dom] = {"ppl": round(a[dom]["ppl"], 5), "ref_ppl": round(r[dom]["ppl"], 5),
                                     "rel_ppl": round(rel, 6), "mean_dnll": round(mean, 6),
                                     "ci95": [round(lo, 6), round(hi, 6)], "n_tokens": len(diff)}
            if dom != "long4k_cached":
                out["arms"][arm][dom]["identity"] = identity(dom, x, y)
            print(f"{arm:24s} {dom:7s} ppl {a[dom]['ppl']:9.5f} vs {r[dom]['ppl']:9.5f} "
                  f"({rel:+.3%})  dNLL {mean:+.5f} [{lo:+.5f}, {hi:+.5f}]  n={len(diff)}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
