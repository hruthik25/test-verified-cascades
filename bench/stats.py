"""
bench/stats.py — significance tests for the CortexFlux paper claims (no API calls).

Claims tested (HumanEval+ and MBPP+, 5 samples/task):
  C1  Cascade (original-test verification) is at least as accurate as Claude Haiku 4.5 alone.
  C2  Cross-model verification catches more of the cheap model's wrong answers than the
      same verifier run by the cheap model itself (agree / tests / judge).
  C3  Self-consistency (≥3/5 and 5/5) does not reduce cascade false accepts vs base tests.

Methods:
  * McNemar exact test (two-sided) on paired decisions for the SAME wrong answers (C2).
  * Task-clustered bootstrap (resample tasks, keep all 5 samples of a task together;
    10,000 draws) for 95% CIs of differences — samples of one task are not independent.
  * Paired sign-flip permutation test on per-task differences (C1, C3).
Holm–Bonferroni correction is applied within each claim family.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.crosscheck_bench import CHEAP, CROSS_V, MID, SELF_V, STRONG, TEST_PASS_THRESHOLD  # noqa: E402
from bench.evalplus_bench import OUT, load_tasks, slug  # noqa: E402
from bench.verify_bench import N_SAMPLES, consistency_pick, load_samples, load_status  # noqa: E402

B = 10_000


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value; b, c = discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def cluster_bootstrap_diff(groups: list[list[tuple[float, float]]], seed: int = 0) -> tuple[float, float, float]:
    """groups: per task, list of paired (x, y) items. Returns mean(x-y), 95% CI over tasks."""
    rng = random.Random(seed)
    items = [it for g in groups for it in g]
    est = sum(x - y for x, y in items) / len(items)
    k = len(groups)
    draws = []
    for _ in range(B):
        sx = sy = n = 0.0
        for _ in range(k):
            g = groups[rng.randrange(k)]
            for x, y in g:
                sx += x; sy += y; n += 1
        draws.append((sx - sy) / n if n else 0.0)
    draws.sort()
    return est, draws[int(0.025 * B)], draws[int(0.975 * B)]


def signflip_p(diffs: list[float], seed: int = 0) -> float:
    """Two-sided paired permutation test (random sign flips) on per-task differences."""
    rng = random.Random(seed)
    obs = abs(sum(diffs))
    hits = sum(1 for _ in range(B) if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= obs - 1e-12)
    return (hits + 1) / (B + 1)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def load_all(ds: str) -> dict:
    tasks = [t["task_id"] for t in load_tasks(ds)]
    st = {m: load_status(ds, m, N_SAMPLES) for m in (CHEAP, MID, STRONG)}
    smp = {m: load_samples(ds, m, N_SAMPLES) for m in (CHEAP, MID, STRONG)}
    beh = json.loads((OUT / f"{ds}__behavior{N_SAMPLES}.json").read_text())
    pr = json.loads((OUT / f"{ds}__test_passrates.json").read_text())
    jd = {j: json.loads((OUT / f"{ds}__judge_by__{slug(j)}.json").read_text()) for j in (SELF_V, CROSS_V)}
    return dict(tasks=tasks, st=st, smp=smp, beh=beh, pr=pr, jd=jd)


def decisions(D: dict, t: str, k: int) -> dict:
    """Accept decisions of each verifier for cheap answer (t, k) that passed base tests."""
    st, beh, pr, jd = D["st"], D["beh"], D["pr"], D["jd"]
    sig = lambda m, j: (beh.get(f"{m}|{t}") or [None] * N_SAMPLES)[j]
    a = sig(CHEAP, k)
    others = [sig(CHEAP, j) for j in range(N_SAMPLES) if j != k and st[CHEAP][t][j][0]]
    tp = lambda auth: (pr[auth].get(t) or [None] * N_SAMPLES)[k]
    return {
        "agree_self": a is not None and a in others,
        "agree_cross": a is not None and a == sig(MID, k) and st[MID][t][k][0],
        "tests_self": (tp(SELF_V) or 0) >= TEST_PASS_THRESHOLD if tp(SELF_V) is not None else False,
        "tests_cross": (tp(CROSS_V) or 0) >= TEST_PASS_THRESHOLD if tp(CROSS_V) is not None else False,
        "judge_self": jd[SELF_V].get(f"{t}|{k}", {}).get("verdict") == "CORRECT",
        "judge_cross": jd[CROSS_V].get(f"{t}|{k}", {}).get("verdict") == "CORRECT",
    }


def claim2(D: dict) -> dict:
    """Cross vs self: caught rate on wrong-but-base-passing cheap answers; kept rate on correct ones."""
    res = {}
    for v in ("agree", "tests", "judge"):
        wrong_groups, correct_groups = [], []
        b = c = 0
        for t in D["tasks"]:
            wg, cg = [], []
            for k in range(N_SAMPLES):
                base, plus = D["st"][CHEAP][t][k]
                if not base:
                    continue
                d = decisions(D, t, k)
                caught_cross, caught_self = not d[f"{v}_cross"], not d[f"{v}_self"]
                if not plus:      # wrong answer: "caught" = rejected
                    wg.append((float(caught_cross), float(caught_self)))
                    b += caught_cross and not caught_self
                    c += caught_self and not caught_cross
                else:             # correct answer: "kept" = accepted
                    cg.append((float(d[f"{v}_cross"]), float(d[f"{v}_self"])))
            if wg:
                wrong_groups.append(wg)
            if cg:
                correct_groups.append(cg)
        est, lo, hi = cluster_bootstrap_diff(wrong_groups)
        kest, klo, khi = cluster_bootstrap_diff(correct_groups, seed=1)
        n_wrong = sum(len(g) for g in wrong_groups)
        res[v] = {"n_wrong": n_wrong,
                  "caught_cross": round(sum(x for g in wrong_groups for x, _ in g) / n_wrong, 8),
                  "caught_self": round(sum(y for g in wrong_groups for _, y in g) / n_wrong, 8),
                  "caught_diff": round(est, 8), "caught_diff_95ci": [round(lo, 8), round(hi, 8)],
                  "mcnemar_b_cross_only": b, "mcnemar_c_self_only": c, "p_mcnemar": mcnemar_exact(b, c),
                  "kept_correct_diff(cross-self)": round(kest, 8), "kept_diff_95ci": [round(klo, 8), round(khi, 8)]}
    adj = holm({v: r["p_mcnemar"] for v, r in res.items()})
    for v in res:
        res[v]["p_holm"] = adj[v]
    return res


def per_task_success(D: dict, strategy: str) -> list[float]:
    st, smp = D["st"], D["smp"]
    out = []
    for t in D["tasks"]:
        s = 0.0
        for k in range(N_SAMPLES):
            if strategy == "haiku":
                s += st[STRONG][t][k][1]
            elif strategy == "cascade":
                chosen = STRONG
                for m in (CHEAP, MID, STRONG):
                    if st[m][t][k][0]:
                        chosen = m; break
                s += st[chosen][t][k][1]
        out.append(s / N_SAMPLES)
    return out


def per_task_fa(D: dict, strategy: str) -> list[float]:
    """Per-task false-accept rate of the cascade under base vs consistency verification."""
    st, beh = D["st"], D["beh"]
    out = []
    for t in D["tasks"]:
        if strategy == "base":
            fa = 0.0
            for k in range(N_SAMPLES):
                chosen = STRONG
                for m in (CHEAP, MID, STRONG):
                    if st[m][t][k][0]:
                        chosen = m; break
                b, p = st[chosen][t][k]
                fa += (b and not p)
            out.append(fa / N_SAMPLES)
        else:
            tau = int(strategy.split("@")[1])
            final = None
            for m in (CHEAP, MID, STRONG):
                ok, k = consistency_pick(st[m][t], beh.get(f"{m}|{t}"), tau)
                if ok:
                    final = float(not st[m][t][k][1]); break
            out.append(final if final is not None else 0.0)
    return out


def run(ds: str) -> dict:
    D = load_all(ds)
    out = {"dataset": ds, "n_tasks": len(D["tasks"]), "bootstrap_draws": B}
    # C1 cascade vs Haiku
    cas, hai = per_task_success(D, "cascade"), per_task_success(D, "haiku")
    diffs = [a - b for a, b in zip(cas, hai)]
    est, lo, hi = cluster_bootstrap_diff([[(a, b)] for a, b in zip(cas, hai)])
    out["C1_cascade_minus_haiku"] = {"cascade": round(sum(cas) / len(cas), 8), "haiku": round(sum(hai) / len(hai), 8),
                                     "diff": round(est, 8), "diff_95ci": [round(lo, 8), round(hi, 8)],
                                     "p_signflip": round(signflip_p(diffs), 8)}
    # C2 cross vs self
    out["C2_cross_vs_self"] = claim2(D)
    # C3 consistency vs base false accepts
    base = per_task_fa(D, "base")
    c3 = {}
    for s in ("consistency@3", "consistency@5"):
        alt = per_task_fa(D, s)
        e, l, h = cluster_bootstrap_diff([[(a, b)] for a, b in zip(alt, base)], seed=2)
        c3[s] = {"fa": round(sum(alt) / len(alt), 8), "fa_base": round(sum(base) / len(base), 8),
                 "diff": round(e, 8), "diff_95ci": [round(l, 8), round(h, 8)],
                 "p_signflip": signflip_p([a - b for a, b in zip(alt, base)])}
    adj = holm({k: v["p_signflip"] for k, v in c3.items()})
    for k in c3:
        c3[k]["p_holm"] = adj[k]
    out["C3_consistency_vs_base_FA"] = c3
    return out


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def main():
    allres = {}
    for ds in ("humaneval", "mbpp"):
        r = run(ds)
        allres[ds] = r
        print(f"\n=== {ds.upper()}+ ({r['n_tasks']} tasks × {N_SAMPLES} samples) ===")
        c1 = r["C1_cascade_minus_haiku"]
        print(f"C1 cascade − Haiku: {c1['diff']*100:+.1f} pts  95% CI [{c1['diff_95ci'][0]*100:+.1f}, {c1['diff_95ci'][1]*100:+.1f}]  p={fmt_p(c1['p_signflip'])}")
        for v, s in r["C2_cross_vs_self"].items():
            print(f"C2 {v:6s} caught: cross {s['caught_cross']*100:.1f}% vs self {s['caught_self']*100:.1f}%  "
                  f"Δ {s['caught_diff']*100:+.1f} pts CI [{s['caught_diff_95ci'][0]*100:+.1f}, {s['caught_diff_95ci'][1]*100:+.1f}]  "
                  f"McNemar b={s['mcnemar_b_cross_only']} c={s['mcnemar_c_self_only']} p={fmt_p(s['p_mcnemar'])} (Holm {fmt_p(s['p_holm'])})  "
                  f"| kept-correct Δ {s['kept_correct_diff(cross-self)']*100:+.1f} pts  (n_wrong={s['n_wrong']})")
        for s, v in r["C3_consistency_vs_base_FA"].items():
            print(f"C3 {s}: FA {v['fa']*100:.1f}% vs base {v['fa_base']*100:.1f}%  Δ {v['diff']*100:+.1f} pts CI "
                  f"[{v['diff_95ci'][0]*100:+.1f}, {v['diff_95ci'][1]*100:+.1f}]  p={fmt_p(v['p_signflip'])} (Holm {fmt_p(v['p_holm'])})")
    path = OUT / "significance_tests.json"
    path.write_text(json.dumps(allres, indent=2))
    print(f"\nsaved → {path}")


if __name__ == "__main__":
    main()
