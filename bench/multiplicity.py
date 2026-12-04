"""
bench/multiplicity.py — Holm-adjusted significance for the families of ΔJ / difference comparisons (no API calls).

Re-runs the existing analyses with the SAME bootstrap draws (same seeds), additionally recording a two-sided
bootstrap p-value for each difference, p = min(1, 2·min(P*(d ≤ 0), P*(d ≥ 0))), floored at 1/B.
Holm's step-down correction is then applied within each family and benchmark:

  agreement  behavioural agreement, ΔJ cross − self, 6 generator→verifier pairs   (review2_analysis.matrix_J)
  tests      model-written tests,   ΔJ cross − self, 6 pairs                      (extend_bench.matrix "tests")
  judge      LLM judge,             ΔJ cross − self, 2 pairs                      (extend_bench.matrix "judge")
  matched    task-matched identical-wrong rate, within − cross, 6 comparisons    (review2_analysis.dependence)

    python -m bench.multiplicity
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bench.extend_bench as xb  # noqa: E402
import bench.review2_analysis as r2  # noqa: E402
from bench.evalplus_bench import OUT  # noqa: E402

B = 10_000


def boot_p(stat, recs, seed=0):
    """identical draws to the original boot(); returns (est, lo, hi, p)."""
    rng = random.Random(seed); n = len(recs)
    est = stat(recs)
    d = sorted(stat([recs[rng.randrange(n)] for _ in range(n)]) for _ in range(B))
    le = sum(x <= 0 for x in d); ge = sum(x >= 0 for x in d)
    p = max(1 / B, min(1.0, 2 * min(le, ge) / B))
    return est, d[int(.025 * B)], d[int(.975 * B)], p


r2.boot = boot_p
xb.boot = boot_p


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1]); m = len(items); out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


def family(entries: dict) -> dict:
    """entries: name -> [est, lo, hi, p]"""
    adj = holm({k: v[3] for k, v in entries.items()})
    return {k: {"est": round(v[0], 8), "ci": [round(v[1], 8), round(v[2], 8)], "p": round(v[3], 8),
                "p_holm": round(adj[k], 8), "sig_raw": v[3] < 0.05, "sig_holm": adj[k] < 0.05} for k, v in entries.items()}


def main():
    res = {}
    for ds in ("humaneval", "mbpp"):
        fam = {}
        fam["agreement"] = family({k: v["dJ"] for k, v in r2.matrix_J(ds).items()})
        fam["tests"] = family({k: v["dJ_vs_self"] for k, v in xb.matrix(ds, "tests").items() if "dJ_vs_self" in v})
        fam["judge"] = family({k: v["dJ_vs_self"] for k, v in xb.matrix(ds, "judge").items() if "dJ_vs_self" in v})
        fam["matched"] = family({k: v["diff"] for k, v in r2.dependence(ds)["matched_same_wrong"].items()})
        res[ds] = fam
        print(f"\n===== {ds.upper()}+ =====")
        for f, entries in fam.items():
            nr = sum(e["sig_raw"] for e in entries.values()); nh = sum(e["sig_holm"] for e in entries.values())
            print(f"[{f}] significant: raw {nr}/{len(entries)}, Holm {nh}/{len(entries)}")
            for k, e in entries.items():
                print(f"   {k:34s} {e['est']*100:+6.1f} [{e['ci'][0]*100:+6.1f},{e['ci'][1]*100:+6.1f}]  p={e['p']:.4f}  p_holm={e['p_holm']:.4f}"
                      f"{'  *' if e['sig_holm'] else ''}")
    (OUT / "multiplicity.json").write_text(json.dumps(res, indent=2))
    print(f"\nsaved → {OUT / 'multiplicity.json'}")


if __name__ == "__main__":
    main()
