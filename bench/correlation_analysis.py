"""
bench/correlation_analysis.py — reviewer-requested analyses (no API calls).

1. Direct error correlation within vs. across models (HumanEval+/MBPP+, 5 samples/model):
     P(E_B | E_A), joint error rate vs. independence, lift controlled for task difficulty,
     and P(same wrong behaviour | both wrong) on probe inputs.
2. Full 3×3 generator × verifier matrix for behavioural agreement.
3. Confusion matrices for every verifier in crosscheck_bench (Gemini answers), with
   precision / recall / FPR / FNR / escalation, and Youden's J = catch − false-reject
   (a random rejecter at rate r catches r of wrong answers, so J > 0 means real signal).
4. Reference-solution failures (why 99.4% / 99.7%).
5. Alternative cascade order (GPT-4o-mini first).
Task-clustered bootstrap (10,000 draws) for CIs throughout.
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.crosscheck_bench import CHEAP, CROSS_V, MID, SELF_V, STRONG, TEST_PASS_THRESHOLD  # noqa: E402
from bench.evalplus_bench import OUT, load_tasks, slug  # noqa: E402
from bench.verify_bench import N_SAMPLES, load_samples, load_status  # noqa: E402

MODELS = [CHEAP, MID, STRONG]
SHORT = {CHEAP: "Gemini", MID: "GPT-4o-mini", STRONG: "Haiku"}
B = 10_000


def cboot(per_task_num, per_task_den, seed=0):
    """Ratio estimate sum(num)/sum(den) with task-clustered bootstrap CI."""
    rng = random.Random(seed)
    k = len(per_task_num)
    est = sum(per_task_num) / max(sum(per_task_den), 1e-12)
    draws = []
    for _ in range(B):
        idx = [rng.randrange(k) for _ in range(k)]
        n = sum(per_task_num[i] for i in idx); d = sum(per_task_den[i] for i in idx)
        draws.append(n / d if d else 0.0)
    draws.sort()
    return est, draws[int(0.025 * B)], draws[int(0.975 * B)]


def load(ds):
    tasks = [t["task_id"] for t in load_tasks(ds)]
    st = {m: load_status(ds, m, N_SAMPLES) for m in MODELS}
    smp = {m: load_samples(ds, m, N_SAMPLES) for m in MODELS}
    beh = json.loads((OUT / f"{ds}__behavior{N_SAMPLES}.json").read_text())
    sig = {m: {t: (beh.get(f"{m}|{t}") or [None] * N_SAMPLES) for t in tasks} for m in MODELS}
    return tasks, st, smp, sig


# ── 1. error correlation ─────────────────────────────────────────────────────
def error_correlation(ds):
    tasks, st, _, sig = load(ds)
    rows = {}
    for a, b in [(m, m) for m in MODELS] + list(itertools.combinations(MODELS, 2)):
        pa_n, pa_d, both_n, both_d, cond_n, cond_d, exp_task, same_n, same_d = ([] for _ in range(9))
        for t in tasks:
            if a == b:   # within-model: distinct sample pairs
                pairs = [(i, j) for i in range(N_SAMPLES) for j in range(N_SAMPLES) if i != j]
            else:        # cross-model: all sample pairs
                pairs = [(i, j) for i in range(N_SAMPLES) for j in range(N_SAMPLES)]
            ea = [not st[a][t][i][1] for i in range(N_SAMPLES)]
            eb = [not st[b][t][j][1] for j in range(N_SAMPLES)]
            both = sum(ea[i] and eb[j] for i, j in pairs)
            n = len(pairs)
            both_n.append(both); both_d.append(n)
            cond_n.append(both); cond_d.append(sum(ea[i] for i, _ in pairs))
            pa_n.append(sum(ea)); pa_d.append(N_SAMPLES)
            # expected joint error if errors were independent GIVEN the task's difficulty
            pa_t = sum(ea) / N_SAMPLES; pb_t = sum(eb) / N_SAMPLES
            if a == b:   # without replacement within one model
                x = sum(ea); exp_task.append(x * (x - 1) / (N_SAMPLES * (N_SAMPLES - 1)) * n)
            else:
                exp_task.append(pa_t * pb_t * n)
            sw = sum(1 for i, j in pairs if ea[i] and eb[j] and sig[a][t][i] is not None and sig[a][t][i] == sig[b][t][j])
            same_n.append(sw); same_d.append(both)
        pA = sum(pa_n) / sum(pa_d)
        pB = sum(not st[b][t][j][1] for t in tasks for j in range(N_SAMPLES)) / (len(tasks) * N_SAMPLES)
        joint = sum(both_n) / sum(both_d)
        cond, clo, chi = cboot(cond_n, cond_d, 1)
        same, slo, shi = cboot(same_n, same_d, 2)
        key = f"{SHORT[a]}–{SHORT[b]}" if a != b else f"{SHORT[a]} (within)"
        rows[key] = {"P(E_A)": round(pA, 8), "P(E_B)": round(pB, 8), "P(both wrong)": round(joint, 8),
                     "independence P(E_A)P(E_B)": round(pA * pB, 8), "lift_vs_independence": round(joint / (pA * pB), 2),
                     "lift_vs_task_controlled": round(sum(both_n) / max(sum(exp_task), 1e-9), 8),
                     "P(E_B|E_A)": round(cond, 8), "P(E_B|E_A)_95ci": [round(clo, 8), round(chi, 8)],
                     "P(same wrong behaviour | both wrong)": round(same, 8), "same_wrong_95ci": [round(slo, 8), round(shi, 8)],
                     "n_both_wrong_pairs": sum(same_d)}
    return rows


# ── 2. 3×3 generator × verifier (behavioural agreement) ─────────────────────
def agreement_matrix(ds):
    tasks, st, _, sig = load(ds)
    out = {}
    for g in MODELS:
        for v in MODELS:
            c_n, c_d, k_n, k_d = [], [], [], []
            for t in tasks:
                cn = cd = kn = kd = 0
                for k in range(N_SAMPLES):
                    b, p = st[g][t][k]
                    if not b:
                        continue
                    s = sig[g][t][k]
                    if v == g:
                        others = [sig[g][t][j] for j in range(N_SAMPLES) if j != k and st[g][t][j][0]]
                        acc = s is not None and s in others
                    else:
                        acc = s is not None and s == sig[v][t][k] and st[v][t][k][0]
                    if p:
                        kd += 1; kn += acc
                    else:
                        cd += 1; cn += (not acc)
                c_n.append(cn); c_d.append(cd); k_n.append(kn); k_d.append(kd)
            catch, lo, hi = cboot(c_n, c_d, 3)
            keep = sum(k_n) / max(sum(k_d), 1)
            out[f"{SHORT[g]}→{SHORT[v]}"] = {"generator": SHORT[g], "verifier": SHORT[v], "self": g == v,
                                            "n_wrong": sum(c_d), "catch": round(catch, 8), "catch_95ci": [round(lo, 8), round(hi, 8)],
                                            "keep_correct": round(keep, 8), "youden_J": round(catch - (1 - keep), 8)}
    return out


# ── 3. confusion matrices for the cheap-tier verifiers ──────────────────────
def confusion(ds):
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
            r = (pr[a].get(t) or [None] * N_SAMPLES)[k]
            return r is not None and r >= TEST_PASS_THRESHOLD
        j = SELF_V if name.endswith("self") else CROSS_V
        return jd[j].get(f"{t}|{k}", {}).get("verdict") == "CORRECT"

    out = {}
    for name in ["agree_self", "agree_cross", "tests_self", "tests_cross", "judge_self", "judge_cross"]:
        ca = fa = fr = cr = 0
        for t in tasks:
            for k in range(N_SAMPLES):
                b, p = st[CHEAP][t][k]
                if not b:
                    continue
                a = dec(name, t, k)
                if p and a: ca += 1
                elif p and not a: fr += 1
                elif (not p) and a: fa += 1
                else: cr += 1
        n = ca + fa + fr + cr
        out[name] = {"correct_accept": ca, "false_accept": fa, "false_reject": fr, "correct_reject": cr,
                     "precision_of_accept": round(ca / max(ca + fa, 1), 8),
                     "recall_correct (keep)": round(ca / max(ca + fr, 1), 8),
                     "catch_wrong (TNR)": round(cr / max(cr + fa, 1), 8),
                     "FPR (wrong accepted)": round(fa / max(cr + fa, 1), 8),
                     "FNR (correct rejected)": round(fr / max(ca + fr, 1), 8),
                     "escalation_rate": round((fr + cr) / max(n, 1), 8),
                     "youden_J": round(cr / max(cr + fa, 1) - fr / max(ca + fr, 1), 8)}
    return out


# ── 4. reference failures ───────────────────────────────────────────────────
def reference_failures(ds):
    p = OUT / f"{ds}_reference_eval_results.json"
    if not p.exists():
        return {"note": "reference eval results not found"}
    ev = json.loads(p.read_text())["eval"]
    fails = []
    for tid, rows in ev.items():
        r = rows[0]
        if r["base_status"] != "pass" or r["plus_status"] != "pass":
            fails.append({"task_id": tid, "base": r["base_status"], "plus": r["plus_status"],
                          "plus_fail_tests": len(r.get("plus_fail_tests") or [])})
    return {"n_tasks": len(ev), "failures": fails}


# ── 5. alternative cascade order ────────────────────────────────────────────
def cascade_orders(ds):
    tasks, st, smp, _ = load(ds)
    out = {}
    for order in ([CHEAP, MID, STRONG], [MID, CHEAP, STRONG]):
        s = c = fa = 0.0
        for t in tasks:
            for k in range(N_SAMPLES):
                chosen = order[-1]
                for m in order:
                    c += smp[m][t][k]["cost"]
                    if st[m][t][k][0]:
                        chosen = m; break
                b, p = st[chosen][t][k]
                s += p; fa += (b and not p)
        n = len(tasks) * N_SAMPLES
        out[" → ".join(SHORT[m] for m in order)] = {"success": round(s / n, 8), "cost_per_1k": round(c / n * 1000, 8),
                                                    "false_accept": round(fa / n, 8)}
    return out


def main():
    res = {}
    for ds in ("humaneval", "mbpp"):
        res[ds] = {"error_correlation": error_correlation(ds), "agreement_matrix": agreement_matrix(ds),
                   "confusion": confusion(ds), "reference_failures": reference_failures(ds),
                   "cascade_orders": cascade_orders(ds)}
        r = res[ds]
        print(f"\n================ {ds.upper()}+ ================")
        print("1) ERROR CORRELATION")
        print(f"{'pair':26s} {'P(E_B|E_A)':>18s} {'lift(indep)':>11s} {'lift(task)':>10s} {'same wrong|both wrong':>24s}")
        for k, v in r["error_correlation"].items():
            print(f"{k:26s} {v['P(E_B|E_A)']*100:5.1f} [{v['P(E_B|E_A)_95ci'][0]*100:4.1f},{v['P(E_B|E_A)_95ci'][1]*100:5.1f}] "
                  f"{v['lift_vs_independence']:>11.2f} {v['lift_vs_task_controlled']:>10.3f} "
                  f"{v['P(same wrong behaviour | both wrong)']*100:8.1f} [{v['same_wrong_95ci'][0]*100:4.1f},{v['same_wrong_95ci'][1]*100:5.1f}]")
        print("2) GENERATOR → VERIFIER (behavioural agreement)")
        for k, v in r["agreement_matrix"].items():
            print(f"  {k:24s} {'SELF ' if v['self'] else 'cross'} catch {v['catch']*100:5.1f} [{v['catch_95ci'][0]*100:4.1f},{v['catch_95ci'][1]*100:5.1f}]  "
                  f"keep {v['keep_correct']*100:5.1f}  J={v['youden_J']:+.3f}  (n_wrong={v['n_wrong']})")
        print("3) CONFUSION (Gemini answers passing base tests)")
        for k, v in r["confusion"].items():
            print(f"  {k:12s} CA={v['correct_accept']:4d} FA={v['false_accept']:3d} FR={v['false_reject']:4d} CR={v['correct_reject']:3d} "
                  f"prec={v['precision_of_accept']:.3f} catch={v['catch_wrong (TNR)']:.3f} FNR={v['FNR (correct rejected)']:.3f} J={v['youden_J']:+.3f}")
        print("4) REFERENCE FAILURES:", json.dumps(r["reference_failures"])[:400])
        print("5) CASCADE ORDERS:", json.dumps(r["cascade_orders"]))
    (OUT / "reviewer_analyses.json").write_text(json.dumps(res, indent=2))
    print(f"\nsaved → {OUT / 'reviewer_analyses.json'}")


if __name__ == "__main__":
    main()
