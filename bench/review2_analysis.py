"""
bench/review2_analysis.py — second-round reviewer analyses (no API calls).

  A. Task-clustered bootstrap CIs for Youden's J and ΔJ = J_cross − J_self
     (3×3 behavioural-agreement matrix and the Gemini verifier table).
  C. Rejection precision: share of rejected (escalated) programs that are actually wrong.
  D. Error dependence in BOTH directions with CIs, plus a task-matched control for
     identical wrong behaviour (only tasks where both a within-model and a cross-model
     wrong pair exist; tasks weighted equally).
  S. Sensitivity: main results excluding tasks whose reference solution fails.
All CIs: task-clustered bootstrap, 10,000 draws (resample tasks with all their samples).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.correlation_analysis import MODELS, SHORT, load  # noqa: E402
from bench.crosscheck_bench import CHEAP, CROSS_V, MID, SELF_V, STRONG, TEST_PASS_THRESHOLD  # noqa: E402
from bench.evalplus_bench import OUT, slug  # noqa: E402
from bench.verify_bench import N_SAMPLES  # noqa: E402

B = 10_000
REF_FAIL = {"humaneval": {"HumanEval/32"}, "mbpp": {"Mbpp/255"}}


def boot(stat, per_task: list, seed=0):
    """stat(list_of_task_records) -> float; returns (est, lo, hi) with task-clustered bootstrap."""
    rng = random.Random(seed)
    est = stat(per_task)
    k = len(per_task)
    draws = sorted(stat([per_task[rng.randrange(k)] for _ in range(k)]) for _ in range(B))
    return est, draws[int(0.025 * B)], draws[int(0.975 * B)]


def J_of(recs, key):
    """recs: per-task dicts with key -> (cr, wrong, fr, correct)."""
    cr = sum(r[key][0] for r in recs); w = sum(r[key][1] for r in recs)
    fr = sum(r[key][2] for r in recs); c = sum(r[key][3] for r in recs)
    return (cr / w if w else 0.0) - (fr / c if c else 0.0)


def rejprec_of(recs, key):
    cr = sum(r[key][0] for r in recs); fr = sum(r[key][2] for r in recs)
    return cr / (cr + fr) if (cr + fr) else 0.0


# ── A + C on the 3×3 behavioural matrix ─────────────────────────────────────
def matrix_J(ds):
    tasks, st, _, sig = load(ds)
    recs = []
    for t in tasks:
        r = {}
        for g in MODELS:
            for v in MODELS:
                cr = w = fr = c = 0
                for k in range(N_SAMPLES):
                    b, p = st[g][t][k]
                    if not b:
                        continue
                    s = sig[g][t][k]
                    if v == g:
                        acc = s is not None and s in [sig[g][t][j] for j in range(N_SAMPLES) if j != k and st[g][t][j][0]]
                    else:
                        acc = s is not None and s == sig[v][t][k] and st[v][t][k][0]
                    if p:
                        c += 1; fr += (not acc)
                    else:
                        w += 1; cr += (not acc)
                r[(g, v)] = (cr, w, fr, c)
        recs.append(r)
    out = {}
    for g in MODELS:
        for v in MODELS:
            if v == g:
                continue
            Jc = boot(lambda R: J_of(R, (g, v)), recs, 11)
            dJ = boot(lambda R: J_of(R, (g, v)) - J_of(R, (g, g)), recs, 12)
            out[f"{SHORT[g]}→{SHORT[v]}"] = {"J_cross": [round(x, 8) for x in Jc], "J_self": round(J_of(recs, (g, g)), 8),
                                            "dJ": [round(x, 8) for x in dJ],
                                            "rejection_precision_cross": round(rejprec_of(recs, (g, v)), 8),
                                            "rejection_precision_self": round(rejprec_of(recs, (g, g)), 8)}
    return out


# ── A + C on the Gemini verifier table ──────────────────────────────────────
def verifier_J(ds):
    tasks, st, _, sig = load(ds)
    pr = json.loads((OUT / f"{ds}__test_passrates.json").read_text())
    jd = {j: json.loads((OUT / f"{ds}__judge_by__{slug(j)}.json").read_text()) for j in (SELF_V, CROSS_V)}

    def dec(name, t, k):
        s = sig[CHEAP][t][k]
        if name == "agree_self":
            return s is not None and s in [sig[CHEAP][t][j] for j in range(N_SAMPLES) if j != k and st[CHEAP][t][j][0]]
        if name == "agree_cross":
            return s is not None and s == sig[MID][t][k] and st[MID][t][k][0]
        if name.startswith("tests"):
            a = SELF_V if name.endswith("self") else CROSS_V
            x = (pr[a].get(t) or [None] * N_SAMPLES)[k]
            return x is not None and x >= TEST_PASS_THRESHOLD
        j = SELF_V if name.endswith("self") else CROSS_V
        return jd[j].get(f"{t}|{k}", {}).get("verdict") == "CORRECT"

    names = ["agree_self", "agree_cross", "tests_self", "tests_cross", "judge_self", "judge_cross"]
    recs = []
    for t in tasks:
        r = {}
        for n in names:
            cr = w = fr = c = 0
            for k in range(N_SAMPLES):
                b, p = st[CHEAP][t][k]
                if not b:
                    continue
                a = dec(n, t, k)
                if p:
                    c += 1; fr += (not a)
                else:
                    w += 1; cr += (not a)
            r[n] = (cr, w, fr, c)
        recs.append(r)
    out = {}
    for v in ("agree", "judge", "tests"):
        out[v] = {"J_self": [round(x, 8) for x in boot(lambda R: J_of(R, f"{v}_self"), recs, 21)],
                  "J_cross": [round(x, 8) for x in boot(lambda R: J_of(R, f"{v}_cross"), recs, 22)],
                  "dJ": [round(x, 8) for x in boot(lambda R: J_of(R, f"{v}_cross") - J_of(R, f"{v}_self"), recs, 23)],
                  "rejection_precision_self": [round(x, 8) for x in boot(lambda R: rejprec_of(R, f"{v}_self"), recs, 24)],
                  "rejection_precision_cross": [round(x, 8) for x in boot(lambda R: rejprec_of(R, f"{v}_cross"), recs, 25)]}
    # base rate: share of base-passing cheap programs that are wrong
    w = sum(r["agree_self"][1] for r in recs); c = sum(r["agree_self"][3] for r in recs)
    out["base_rate_wrong_among_base_passing"] = round(w / (w + c), 8)
    return out


# ── D: dependence both directions + task-matched identical-behaviour control ─
def dependence(ds):
    tasks, st, _, sig = load(ds)
    E = {m: {t: [not st[m][t][k][1] for k in range(N_SAMPLES)] for t in tasks} for m in MODELS}
    out = {"conditional": {}, "matched_same_wrong": {}}
    for a in MODELS:
        for b in MODELS:
            recs = []
            for t in tasks:
                pairs = [(i, j) for i in range(N_SAMPLES) for j in range(N_SAMPLES) if (a != b or i != j)]
                both = sum(E[a][t][i] and E[b][t][j] for i, j in pairs)
                cond_d = sum(E[a][t][i] for i, _ in pairs)
                recs.append((both, cond_d))
            est = boot(lambda R: sum(x for x, _ in R) / max(sum(y for _, y in R), 1), recs, 31)
            out["conditional"][f"P({SHORT[b]} wrong | {SHORT[a]} wrong)"] = [round(x, 8) for x in est]
    # task-matched, task-weighted identical wrong behaviour: within(m) vs cross(m, other)
    for m in MODELS:
        for o in MODELS:
            if o == m:
                continue
            recs = []
            for t in tasks:
                wi = [(i, j) for i in range(N_SAMPLES) for j in range(N_SAMPLES) if i < j and E[m][t][i] and E[m][t][j]]
                cx = [(i, j) for i in range(N_SAMPLES) for j in range(N_SAMPLES) if E[m][t][i] and E[o][t][j]]
                if not wi or not cx:
                    continue
                same_w = sum(sig[m][t][i] is not None and sig[m][t][i] == sig[m][t][j] for i, j in wi) / len(wi)
                same_c = sum(sig[m][t][i] is not None and sig[m][t][i] == sig[o][t][j] for i, j in cx) / len(cx)
                recs.append((same_w, same_c))
            if not recs:
                continue
            w = boot(lambda R: sum(x for x, _ in R) / len(R), recs, 41)
            c = boot(lambda R: sum(y for _, y in R) / len(R), recs, 42)
            d = boot(lambda R: sum(x - y for x, y in R) / len(R), recs, 43)
            out["matched_same_wrong"][f"{SHORT[m]} within vs {SHORT[m]}–{SHORT[o]}"] = {
                "n_tasks": len(recs), "within": [round(x, 8) for x in w], "cross": [round(x, 8) for x in c],
                "diff": [round(x, 8) for x in d]}
    return out


# ── S: sensitivity excluding reference-failure tasks ────────────────────────
def sensitivity(ds):
    tasks, st, smp, _ = load(ds)
    keep = [t for t in tasks if t not in REF_FAIL[ds]]
    res = {}
    for label, T in (("all", tasks), ("excl_ref_failures", keep)):
        n = len(T) * N_SAMPLES
        hs = sum(st[STRONG][t][k][1] for t in T for k in range(N_SAMPLES)) / n
        cs = cf = cc = 0.0
        for t in T:
            for k in range(N_SAMPLES):
                chosen = STRONG
                for m in (CHEAP, MID, STRONG):
                    cc += smp[m][t][k]["cost"]
                    if st[m][t][k][0]:
                        chosen = m; break
                b, p = st[chosen][t][k]
                cs += p; cf += (b and not p)
        hcost = sum(smp[STRONG][t][k]["cost"] for t in T for k in range(N_SAMPLES)) / n
        res[label] = {"n_tasks": len(T), "haiku": round(hs, 8), "cascade": round(cs / n, 8), "false_accept": round(cf / n, 8),
                      "cost_ratio_haiku_over_cascade": round(hcost / (cc / n), 2)}
    return res


def main():
    allr = {}
    for ds in ("humaneval", "mbpp"):
        r = {"matrix_J": matrix_J(ds), "verifier_J": verifier_J(ds), "dependence": dependence(ds), "sensitivity": sensitivity(ds)}
        allr[ds] = r
        f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]"
        print(f"\n=========== {ds.upper()}+ ===========")
        print("A) 3×3 agreement: J_cross (CI) | J_self | ΔJ (CI) | rejection precision cross/self")
        for k, v in r["matrix_J"].items():
            print(f"  {k:22s} {f(v['J_cross'])}  self {v['J_self']:+.3f}  ΔJ {f(v['dJ'])}  rejprec {v['rejection_precision_cross']:.3f}/{v['rejection_precision_self']:.3f}")
        print("A/C) Gemini verifiers: J self | J cross | ΔJ | rejection precision self | cross")
        for v in ("agree", "judge", "tests"):
            x = r["verifier_J"][v]
            print(f"  {v:6s} {f(x['J_self'])}  {f(x['J_cross'])}  ΔJ {f(x['dJ'])}  rp {x['rejection_precision_self'][0]:.3f} [{x['rejection_precision_self'][1]:.3f},{x['rejection_precision_self'][2]:.3f}] | "
                  f"{x['rejection_precision_cross'][0]:.3f} [{x['rejection_precision_cross'][1]:.3f},{x['rejection_precision_cross'][2]:.3f}]")
        print(f"  base rate wrong among base-passing Gemini programs: {r['verifier_J']['base_rate_wrong_among_base_passing']}")
        print("D) conditional error (both directions):")
        for k, v in r["dependence"]["conditional"].items():
            print(f"  {k:40s} {v[0]*100:5.1f} [{v[1]*100:4.1f},{v[2]*100:5.1f}]")
        print("D) task-matched identical wrong behaviour (task-weighted):")
        for k, v in r["dependence"]["matched_same_wrong"].items():
            print(f"  {k:36s} n={v['n_tasks']:3d}  within {v['within'][0]*100:5.1f}  cross {v['cross'][0]*100:5.1f}  diff {v['diff'][0]*100:+5.1f} [{v['diff'][1]*100:+5.1f},{v['diff'][2]*100:+5.1f}]")
        print("S) sensitivity:", json.dumps(r["sensitivity"]))
    (OUT / "review2_analyses.json").write_text(json.dumps(allr, indent=2, default=str))
    print(f"\nsaved → {OUT / 'review2_analyses.json'}")


if __name__ == "__main__":
    main()
