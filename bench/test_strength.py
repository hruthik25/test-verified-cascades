"""
bench/test_strength.py — controlled verifier-strength experiment (no API calls).

Holds tasks, candidate programs (the existing 5 samples × 3 models) and the final
evaluation tests fixed, and varies only how many tests the cascade may use to decide.

  1. score   Re-run every saved program on base + ALL Plus tests with the official
             EvalPlus checker (check_correctness, fast_check=False) and keep the raw
             per-test pass/fail array. Tests not reached (crash/timeout) count as failed.
             Resumable: results are appended to bench/data/evalplus/per_test__{ds}.jsonl.
  2. analyze For each task, split Plus tests at random into a held-out half H (ground truth
             = base + H) and a verification pool P. The cascade's verifier is base tests +
             the first f·|P| tests of a shuffled P, f ∈ {0, 1, 2, 5, 10, 25, 50, 100}%.
             Repeated over 20 random splits; task-clustered bootstrap CIs.

    python -m bench.test_strength score   --ds humaneval mbpp --parallel 6
    python -m bench.test_strength analyze
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.evalplus_bench import OUT, env as eval_env, slug  # noqa: E402

os.environ.update({k: v for k, v in eval_env().items() if k.startswith(("EVALPLUS", "HUMANEVAL", "MBPP"))})

from bench.crosscheck_bench import CHEAP, MID, STRONG  # noqa: E402
from bench.verify_bench import N_SAMPLES, combined_path, load_samples  # noqa: E402

MODELS = [CHEAP, MID, STRONG]
DATA = ROOT / "bench" / "data" / "evalplus"
FRACS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0]
N_SPLITS = 20
B = 10_000


def per_test_path(ds):
    return DATA / f"per_test__{ds}.jsonl"


# ── 1. scoring ──────────────────────────────────────────────────────────────
_CTX: dict = {}


def _init(ds):
    from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash
    from evalplus.evaluate import MBPP_OUTPUT_NOT_NONE_TASKS, get_groundtruth
    if ds == "humaneval":
        probs = get_human_eval_plus(); h = get_human_eval_plus_hash()
        exp = get_groundtruth(probs, h, [])
    else:
        probs = get_mbpp_plus(); h = get_mbpp_plus_hash()
        exp = get_groundtruth(probs, h, MBPP_OUTPUT_NOT_NONE_TASKS)
    _CTX.update(ds=ds, probs=probs, exp=exp)


def _run(job):
    from evalplus.evaluate import check_correctness
    model, tid, k, solution = job
    p = _CTX["probs"][tid]
    r = check_correctness(_CTX["ds"], k, p, solution, _CTX["exp"][tid], base_only=False, fast_check=False)
    def bits(res, n):
        stat, det = res
        d = [bool(x) for x in det] + [False] * (n - len(det))   # unreached → failed
        return stat, "".join("1" if x else "0" for x in d)
    bs, bb = bits(r["base"], len(p["base_input"]))
    ps, pb = bits(r["plus"], len(p["plus_input"]))
    return {"model": model, "task_id": tid, "k": k, "base_status": bs, "plus_status": ps, "base": bb, "plus": pb}


def audit_path(ds):
    return DATA / f"per_test_audit__{ds}.jsonl"


def _run_indep(job):
    """Re-run one program with EACH Plus test in its own process, so no outcome depends on another test."""
    from evalplus.eval import PASS, untrusted_check
    model, tid, k, solution = job
    p, e = _CTX["probs"][tid], _CTX["exp"][tid]
    bits = []
    for i, inp in enumerate(p["plus_input"]):
        stat, _ = untrusted_check(_CTX["ds"], solution, [inp], p["entry_point"], expected=[e["plus"][i]],
                                  atol=p["atol"], ref_time=[e["plus_time"][i]], fast_check=False)
        bits.append("1" if stat == PASS else "0")
    return {"model": model, "task_id": tid, "k": k, "plus": "".join(bits)}


def audit(ds, parallel):
    """Leakage audit: programs whose Plus run did not finish normally (whole process killed) may have
    unreached tests recorded as failed. Re-run every such base-passing program test-by-test."""
    rows = [json.loads(l) for l in per_test_path(ds).read_text().splitlines()]
    sus = [r for r in rows if r["base_status"] == "pass" and r["plus_status"] not in ("pass", "fail")]
    sol = {}
    for m in MODELS:
        per: dict = {}
        for line in combined_path(ds, m, N_SAMPLES).read_text().splitlines():
            r = json.loads(line); per.setdefault(r["task_id"], []).append(r["solution"])
        sol[m] = per
    jobs = [(r["model"], r["task_id"], r["k"], sol[r["model"]][r["task_id"]][r["k"]]) for r in sus]
    print(f"[{ds}] {len(jobs)} base-passing programs with an aborted Plus run → re-running test-by-test", flush=True)
    with ProcessPoolExecutor(max_workers=parallel, initializer=_init, initargs=(ds,)) as ex:
        new = list(ex.map(_run_indep, jobs))
    old = {(r["model"], r["task_id"], r["k"]): r["plus"] for r in sus}
    for r in new:
        o = old[(r["model"], r["task_id"], r["k"])]
        r["changed_tests"] = sum(a != b for a, b in zip(o, r["plus"]))
        r["old_pass"], r["new_pass"] = o.count("1"), r["plus"].count("1")
        print(f"  {r['model'].split('/')[-1]:24s} {r['task_id']:14s} k={r['k']}  passing tests {r['old_pass']} → {r['new_pass']} of {len(o)}", flush=True)
    audit_path(ds).write_text("".join(json.dumps(r) + "\n" for r in new))


def score(ds, parallel):
    done = set()
    path = per_test_path(ds)
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line); done.add((r["model"], r["task_id"], r["k"]))
    jobs = []
    for m in MODELS:
        rows: dict = {}
        for line in combined_path(ds, m, N_SAMPLES).read_text().splitlines():
            r = json.loads(line); rows.setdefault(r["task_id"], []).append(r)
        for tid, rs in rows.items():
            for k, r in enumerate(rs):
                if (m, tid, k) not in done:
                    jobs.append((m, tid, k, r["solution"]))
    print(f"[{ds}] {len(done)} done, {len(jobs)} to score", flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=parallel, initializer=_init, initargs=(ds,)) as ex, path.open("a") as f:
        futs = [ex.submit(_run, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n"); f.flush()
            if i % 200 == 0 or i == len(jobs):
                print(f"[{ds}] {i}/{len(jobs)}", flush=True)


def rescore_mismatches(ds, parallel=1):
    """Re-run, with low parallelism, programs whose full-Plus status disagrees with the
    official evaluation (timing noise on near-limit tests); keep the rerun result."""
    from bench.verify_bench import load_status
    path = per_test_path(ds)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    st = {m: load_status(ds, m, N_SAMPLES) for m in MODELS}
    sol = {}
    for m in MODELS:
        per: dict = {}
        for line in combined_path(ds, m, N_SAMPLES).read_text().splitlines():
            r = json.loads(line); per.setdefault(r["task_id"], []).append(r["solution"])
        sol[m] = per
    def full_ok(r):
        return r["base_status"] == "pass" and r["plus_status"] == "pass"
    bad = [i for i, r in enumerate(rows) if full_ok(r) != st[r["model"]][r["task_id"]][r["k"]][1]
           or (r["base_status"] == "pass") != st[r["model"]][r["task_id"]][r["k"]][0]]
    print(f"[{ds}] {len(bad)} mismatches → rescoring with parallel={parallel}", flush=True)
    if not bad:
        return
    jobs = [(rows[i]["model"], rows[i]["task_id"], rows[i]["k"], sol[rows[i]["model"]][rows[i]["task_id"]][rows[i]["k"]]) for i in bad]
    with ProcessPoolExecutor(max_workers=parallel, initializer=_init, initargs=(ds,)) as ex:
        new = list(ex.map(_run, jobs))
    fixed = 0
    for i, r in zip(bad, new):
        fixed += full_ok(r) == st[r["model"]][r["task_id"]][r["k"]][1]
        rows[i] = r
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[{ds}] rescored {len(bad)}; now agree with official: {fixed}/{len(bad)}", flush=True)


# ── 2. analysis ─────────────────────────────────────────────────────────────
def load_per_test(ds, use_audit=True):
    out: dict = {}
    for line in per_test_path(ds).read_text().splitlines():
        r = json.loads(line)
        out.setdefault(r["model"], {}).setdefault(r["task_id"], {})[r["k"]] = r
    if use_audit and audit_path(ds).exists():   # replace aborted runs by independent per-test outcomes
        for line in audit_path(ds).read_text().splitlines():
            a = json.loads(line); out[a["model"]][a["task_id"]][a["k"]]["plus"] = a["plus"]
    return out


def analyze_ds(ds, use_audit=True, dedup=False):
    pt = load_per_test(ds, use_audit)
    if dedup:
        _init(ds)
    smp = {m: load_samples(ds, m, N_SAMPLES) for m in MODELS}
    tasks = sorted(pt[CHEAP])
    # sanity: full-Plus status must match the original official evaluation
    from bench.verify_bench import load_status
    st = {m: load_status(ds, m, N_SAMPLES) for m in MODELS}
    agree = sum((pt[m][t][k]["base_status"] == "pass" and pt[m][t][k]["plus_status"] == "pass") == st[m][t][k][1]
                for m in MODELS for t in tasks for k in range(N_SAMPLES))
    total = len(MODELS) * len(tasks) * N_SAMPLES

    # per task: arrays per (model,k)
    per_task = {}   # tid -> {frac: [succ_sum, fa_sum, cost_sum, n]} averaged over splits
    single = {m: [] for m in MODELS}
    for ti, t in enumerate(tasks):
        n_plus = len(pt[CHEAP][t][0]["plus"])
        acc = {f: [0.0] * 6 for f in FRACS}   # succ, false accept, cost, fallback, fallback correct, accepted correct
        s_single = {m: 0.0 for m in MODELS}
        for sp in range(N_SPLITS):
            rng = random.Random(f"{ds}|{t}|{sp}")
            idx = list(range(n_plus)); rng.shuffle(idx)
            H = idx[: n_plus // 2]; P = idx[n_plus // 2:]
            if dedup:   # sensitivity: drop pool tests whose input value also occurs in the held-out half
                key = [repr(x) for x in _CTX["probs"][t]["plus_input"]]
                hk = {key[i] for i in H}
                P = [i for i in P if key[i] not in hk]
            def ok(m, k, sub):
                r = pt[m][t][k]
                return "0" not in r["base"] and all(r["plus"][i] == "1" for i in sub)
            gt = {(m, k): ok(m, k, H) for m in MODELS for k in range(N_SAMPLES)}
            for m in MODELS:
                s_single[m] += sum(gt[(m, k)] for k in range(N_SAMPLES)) / N_SAMPLES
            for f in FRACS:
                sub = P[: round(f * len(P))]
                for k in range(N_SAMPLES):
                    chosen, cost, accepted = STRONG, 0.0, False
                    for m in MODELS:
                        cost += smp[m][t][k]["cost"]
                        if ok(m, k, sub):
                            chosen, accepted = m, True; break
                    good = gt[(chosen, k)]   # fallback (no tier passes) returns Haiku's program, unverified
                    acc[f][0] += good; acc[f][1] += (accepted and not good); acc[f][2] += cost
                    acc[f][3] += (not accepted); acc[f][4] += (not accepted and good); acc[f][5] += (accepted and good)
        denom = N_SPLITS * N_SAMPLES
        per_task[t] = {f: [v / denom for v in acc[f]] for f in FRACS}
        for m in MODELS:
            single[m].append(s_single[m] / N_SPLITS)

    def boot(vals, seed):
        r = random.Random(seed); n = len(vals)
        d = sorted(sum(vals[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
        return sum(vals) / n, d[int(.025 * B)], d[int(.975 * B)]

    npl = [len(pt[CHEAP][t][0]["plus"]) for t in tasks]
    mean_extra = {f"{int(f*100)}%": round(sum(round(f * (n - n // 2)) for n in npl) / len(tasks), 2) for f in FRACS}
    res = {"mean_base_tests": round(sum(len(pt[CHEAP][t][0]["base"]) for t in tasks) / len(tasks), 2),
           "mean_heldout_tests": round(sum(n // 2 for n in npl) / len(tasks), 2), "mean_extra_tests": mean_extra,
           "sanity_full_plus_matches_official": f"{agree}/{total}", "n_tasks": len(tasks), "n_splits": N_SPLITS,
           "single_models_heldout_success": {m: round(sum(v) / len(v), 8) for m, v in single.items()}, "cascade": {}}
    for i, f in enumerate(FRACS):
        s = boot([per_task[t][f][0] for t in tasks], 100 + i)
        fa = boot([per_task[t][f][1] for t in tasks], 200 + i)
        c = sum(per_task[t][f][2] for t in tasks) / len(tasks)
        fb = sum(per_task[t][f][3] for t in tasks) / len(tasks)
        fbc = sum(per_task[t][f][4] for t in tasks) / len(tasks)
        acc_ok = sum(per_task[t][f][5] for t in tasks) / len(tasks)
        wrong = boot([1 - per_task[t][f][0] for t in tasks], 600 + i)
        res["cascade"][f"{int(f*100)}%"] = {"success": [round(x, 8) for x in s], "false_accept": [round(x, 8) for x in fa],
                                            "cost_per_1k": round(c * 1000, 8),
                                            "wrong_output": [round(x, 8) for x in wrong],          # = false accept + wrong fallback
                                            "fallback_rate": round(fb, 8), "fallback_wrong": round(fb - fbc, 8),
                                            "fallback_accuracy": round(fbc / fb, 8) if fb else None,
                                            "coverage": round(1 - fb, 8),                           # share answered with a verified program
                                            "accepted_accuracy": round(acc_ok / (1 - fb), 8) if fb < 1 else None}
    # paired cascade − single model (held-out ground truth), per verifier strength
    res["cascade_minus_single"] = {}
    for m in MODELS:
        res["cascade_minus_single"][slug(m)] = {
            f"{int(f*100)}%": [round(x, 8) for x in boot([per_task[t][f][0] - single[m][ti] for ti, t in enumerate(tasks)], 400 + i)]
            for i, f in enumerate(FRACS)}
    # paired difference: 0% vs 100% of the verification pool
    d = boot([per_task[t][1.0][1] - per_task[t][0.0][1] for t in tasks], 300)
    res["fa_diff_100_vs_0"] = [round(x, 8) for x in d]
    d = boot([per_task[t][1.0][0] - per_task[t][0.0][0] for t in tasks], 301)
    res["success_diff_100_vs_0"] = [round(x, 8) for x in d]
    d = boot([per_task[t][1.0][3] - per_task[t][0.0][3] for t in tasks], 302)
    res["fallback_diff_100_vs_0"] = [round(x, 8) for x in d]
    return res


def analyze(use_audit=True, dedup=False):
    out = {}
    for ds in ("humaneval", "mbpp"):
        if not per_test_path(ds).exists():
            continue
        r = analyze_ds(ds, use_audit, dedup); out[ds] = r
        print(f"\n===== {ds.upper()}+  (sanity {r['sanity_full_plus_matches_official']}) =====")
        print("single models (held-out GT):", {slug(m): v for m, v in r["single_models_heldout_success"].items()})
        for f, v in r["cascade"].items():
            print(f"  verifier = base + {f:>4s} of pool: success {v['success'][0]*100:5.1f} [{v['success'][1]*100:4.1f},{v['success'][2]*100:4.1f}]"
                  f"  FA {v['false_accept'][0]*100:5.2f} [{v['false_accept'][1]*100:4.2f},{v['false_accept'][2]*100:4.2f}]  ${v['cost_per_1k']:.3f}/1k"
                  f"  | wrong {v['wrong_output'][0]*100:5.2f}  fallback {v['fallback_rate']*100:5.2f} (wrong {v['fallback_wrong']*100:5.2f})"
                  f"  coverage {v['coverage']*100:5.1f}  accepted-acc {v['accepted_accuracy']*100:5.1f}")
        print("  ΔFA (100% − 0%):", r["fa_diff_100_vs_0"], " Δsuccess:", r["success_diff_100_vs_0"])
        print("  cascade − Haiku (paired):", {f: [round(x * 100, 1) for x in v] for f, v in r["cascade_minus_single"][slug(STRONG)].items()})
    name = ("test_strength_summary.json" if use_audit else "test_strength_summary__no_audit.json")
    if dedup:
        name = name.replace(".json", "__dedup.json")
    (OUT / name).write_text(json.dumps(out, indent=2))
    print(f"\nsaved → {OUT / name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "rescore", "audit", "analyze", "analyze_noaudit", "analyze_dedup"])
    ap.add_argument("--ds", nargs="+", default=["humaneval", "mbpp"])
    ap.add_argument("--parallel", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    a = ap.parse_args()
    if a.cmd == "score":
        for ds in a.ds:
            score(ds, a.parallel)
    elif a.cmd == "rescore":
        for ds in a.ds:
            rescore_mismatches(ds, 1)
    elif a.cmd == "audit":
        for ds in a.ds:
            audit(ds, a.parallel)
    elif a.cmd == "analyze_dedup":
        analyze(dedup=True)
    elif a.cmd == "analyze_noaudit":
        analyze(use_audit=False)
    else:
        analyze()
