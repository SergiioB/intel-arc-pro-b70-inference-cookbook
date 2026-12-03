#!/usr/bin/env python3
"""Paired top-k KL divergence between arms of one model (same long4k rows, same positions).

usage: b70-paired-kld.py <arms_dir> <reference_arm> [arm ...]
Reads <arms_dir>/<arm>.topk.json.gz written by the `kld` step of b70-hf-int4-g16-live-arms.py:
for every scored long4k position, the server's top-k token ids with their logprobs and the logprob
and id of the actual next token.

The server returns only the top k of each distribution, so the full KL(ref || arm) is not known.
This script reports a lower bound that needs no guessing: it partitions the vocabulary into
  - one cell per token that is in both top-k lists or is the actual next token (both logprobs known),
  - one residual cell holding everything else (its mass is 1 minus the known cells, under each arm; widened by
    the 1e-5-nat rounding of the stored logprobs so the term stays a lower bound).
KL over any partition of the vocabulary is <= the full KL (data-processing inequality), so
`kl_lb` is a lower bound per position.  `ref_topk_mass` is how much of the reference distribution
the top k covered; when it is near 1 the bound is near the full KL.

Per arm, against the reference, split into all / cached (position >= 2048, attends over KV read back
from the cache) / uncached positions: mean, median, p99, p99.9 and max of kl_lb, a 95% block-bootstrap
CI of the mean (32-position blocks within rows, 2,000 resamples, seed 0), top-1 agreement, and the
mean top-k overlap.  It also recomputes long4k PPL from the stored actual-token logprobs.
Prints one text line per arm and split, then the whole result as JSON on the last line.
"""
import gzip, hashlib, json, math, random, sys
from pathlib import Path

ROW, FIRST, CHUNK = 4096, 512, 2048
BLOCK = 32
# The harness stores logprobs rounded to 1e-5 nats, so a probability built from them is off by at most
# a factor exp(5e-6): a summed mass by at most 5e-6.  RES widens each residual by more than that.
RES = 1e-5


def load(d, arm):
    f = Path(d) / f"{arm}.topk.json.gz"
    with gzip.open(f, "rt") as g:
        t = json.load(g)
    if (t["first"], t["row_len"], t["prefill_chunk"]) != (FIRST, ROW, CHUNK):
        raise ValueError(f"{arm}: layout {t['first'], t['row_len'], t['prefill_chunk']} is not {(FIRST, ROW, CHUNK)}")
    for r in t["rows"]:
        if len(r) != ROW - FIRST:
            raise ValueError(f"{arm}: row with {len(r)} positions, expected {ROW - FIRST}")
    t["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    return t


def kl_lb(ref, arm):
    """Partition KL(ref || arm) over {shared top-k ids + actual token} + residual. Returns (kl, ref_mass, overlap)."""
    (ri, rl, ra, rt), (ai, al, aa, at) = ref, arm
    if rt != at:
        raise ValueError(f"actual token {rt} in the reference, {at} in the arm: rows are not the same")
    rp, ap = dict(zip(ri, rl)), dict(zip(ai, al))
    cells = [(rp[t], ap[t]) for t in rp if t in ap]
    if not (rt in rp and rt in ap):
        cells.append((ra, aa))
    kl = sum(math.exp(x) * (x - y) for x, y in cells)
    pr = 1.0 - sum(math.exp(x) for x, _ in cells)
    pa = 1.0 - sum(math.exp(y) for _, y in cells)
    # The residual term p*log(p/q) grows with p and falls with q, so take the smallest p and the largest q
    # the rounding allows.  A residual that rounds to 0 or below is not taken as 0: the arm's true mass there
    # can be up to RES, and dividing by a tiny floor would inflate the bound.
    p_lo, q_hi = pr - RES, max(pa, 0.0) + RES
    if p_lo > 0:
        kl += p_lo * math.log(p_lo / q_hi)
    return max(kl, 0.0), sum(math.exp(x) for x in rl), len(set(ri) & set(ai)) / len(ri)


def q(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))]


def boot_ci(rows, n=2000, seed=0):
    blocks = [r[i:i + BLOCK] for r in rows for i in range(0, len(r), BLOCK) if r[i:i + BLOCK]]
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


def summary(rows):
    flat = [x for r in rows for x in r]
    lo, hi = boot_ci(rows)
    return {"n": len(flat), "mean": sum(flat) / len(flat), "ci95": [lo, hi], "median": q(flat, 0.5),
            "p99": q(flat, 0.99), "p999": q(flat, 0.999), "max": max(flat)}


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: b70-paired-kld.py <arms_dir> <reference_arm> [arm ...]")
    d, ref_name, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
    ref = load(d, ref_name)
    out = {"reference": ref_name, "k": ref["k"], "reference_sha256": ref["sha256"], "arms": {}}
    splits = {"all": lambda j: True, "cached": lambda j: j >= CHUNK - FIRST, "uncached": lambda j: j < CHUNK - FIRST}
    for name in arms:
        a = load(d, name)
        if a["k"] != ref["k"] or len(a["rows"]) != len(ref["rows"]):
            raise ValueError(f"{name}: k={a['k']} rows={len(a['rows'])} against k={ref['k']} rows={len(ref['rows'])}")
        per = [[kl_lb(rp, ap) for rp, ap in zip(rr, ar)] for rr, ar in zip(ref["rows"], a["rows"])]
        top1 = [[rp[0][0] == ap[0][0] for rp, ap in zip(rr, ar)] for rr, ar in zip(ref["rows"], a["rows"])]
        nll = [-p[2] for r in a["rows"] for p in r]
        res = {"sha256": a["sha256"], "identical_to_reference": a["sha256"] == ref["sha256"],
               "long4k_ppl": math.exp(sum(nll) / len(nll)), "splits": {}}
        for s, keep in splits.items():
            kl = [[v[0] for j, v in enumerate(r) if keep(j)] for r in per]
            t1 = [x for r in top1 for j, x in enumerate(r) if keep(j)]
            mass = [v[1] for r in per for j, v in enumerate(r) if keep(j)]
            ov = [v[2] for r in per for j, v in enumerate(r) if keep(j)]
            res["splits"][s] = {"kl_lb": summary(kl), "top1_agree": sum(t1) / len(t1),
                                "ref_topk_mass_mean": sum(mass) / len(mass), "ref_topk_mass_min": min(mass),
                                "topk_overlap_mean": sum(ov) / len(ov)}
            k = res["splits"][s]["kl_lb"]
            print(f"{name:24s} {s:8s} KL>= mean {k['mean']:.6f} [{k['ci95'][0]:.6f}, {k['ci95'][1]:.6f}] "
                  f"p99 {k['p99']:.5f} p99.9 {k['p999']:.5f} max {k['max']:.4f}  top1 {res['splits'][s]['top1_agree']:.4%} "
                  f"mass {res['splits'][s]['ref_topk_mass_mean']:.5f}  n={k['n']}")
        out["arms"][name] = res
    print(json.dumps(out))


if __name__ == "__main__":
    main()
