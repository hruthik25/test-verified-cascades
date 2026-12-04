"""
bench/extend_bench.py — paid extensions requested in review (separate output files; the
paper's existing result files are never modified).

  A. haiku_tests   Claude Haiku 4.5 writes tests (same prompt as crosscheck_bench), then
     runtests_all  every generator's base-passing programs are run against tests written by
                   each of the three models → full 3×3 for model-written tests.
  B. judge_more    Gemini and GPT-4o-mini judge GPT-4o-mini's and Haiku's base-passing programs
                   (same prompt as crosscheck_bench). Haiku as judge is omitted (cost).
  C. greedy_gen    One temperature-0 sample per task and model; greedy_eval scores it with the
     greedy_eval   official EvalPlus evaluator.
  analyze          Confusion metrics, Youden's J with task-clustered CIs, greedy cascade.

A hard spending cap (--cap, USD, measured on OpenRouter's credits endpoint) stops paid steps.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.code_bench import call_openrouter, extract_code  # noqa: E402
from bench.crosscheck_bench import (CHEAP, MID, STRONG, TEST_PASS_THRESHOLD, _VERDICT, gen_tests,  # noqa: E402
                                    run_tests_on_samples, spec_text)
from bench.evalplus_bench import OUT, env, load_tasks, make_prompt, slug  # noqa: E402
from bench.verify_bench import N_SAMPLES, load_samples, load_status  # noqa: E402

MODELS = [CHEAP, MID, STRONG]
SHORT = {CHEAP: "Gemini", MID: "GPT-4o-mini", STRONG: "Haiku"}
B = 10_000
STATE = OUT / "extend_spend.json"


def usage_now() -> float:
    req = urllib.request.Request("https://openrouter.ai/api/v1/credits",
                                 headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return float(json.loads(r.read())["data"]["total_usage"])


def check_cap(cap: float):
    s = json.loads(STATE.read_text()) if STATE.exists() else {}
    if "start_usage" not in s:
        s["start_usage"] = usage_now(); STATE.write_text(json.dumps(s))
    spent = usage_now() - s["start_usage"]
    print(f"  [spend so far ${spent:.3f} / cap ${cap:.2f}]", flush=True)
    if spent >= cap:
        sys.exit(f"spending cap reached (${spent:.3f}); stopping")


# ── A ───────────────────────────────────────────────────────────────────────
def runtests_all(ds: str, workers: int):
    tasks = [t["task_id"] for t in load_tasks(ds)]
    smp = {g: load_samples(ds, g, N_SAMPLES) for g in MODELS}
    tests = {a: {json.loads(l)["task_id"]: json.loads(l)["tests"]
                 for l in (OUT / f"{ds}__tests_by__{slug(a)}.jsonl").read_text().splitlines()} for a in MODELS}
    out = {}
    for g in MODELS:
        out[g] = {}
        for a in MODELS:
            def work(tid):
                return tid, run_tests_on_samples([smp[g][tid][k]["solution"] for k in range(N_SAMPLES)], tests[a][tid])
            with cf.ThreadPoolExecutor(workers) as ex:
                out[g][a] = dict(ex.map(work, tasks))
            print(f"[{ds}] tests by {SHORT[a]} on {SHORT[g]} programs", flush=True)
    (OUT / f"{ds}__test_passrates_3x3.json").write_text(json.dumps(out))


# ── B ───────────────────────────────────────────────────────────────────────
def judge_path(ds, g, j):
    if g == CHEAP:   # existing files from crosscheck_bench (Gemini programs)
        return OUT / f"{ds}__judge_by__{slug(j)}.json"
    return OUT / f"{ds}__judge3x3__{slug(g)}__by__{slug(j)}.json"


def judge_more(ds: str, workers: int, cap: float):
    key = os.environ["OPENROUTER_API_KEY"]
    tasks = {t["task_id"]: t for t in load_tasks(ds)}
    for g in (MID, STRONG):
        smp = load_samples(ds, g, N_SAMPLES); st = load_status(ds, g, N_SAMPLES)
        items = [(tid, k) for tid in tasks for k in range(N_SAMPLES) if st[tid][k][0]]
        for j in (CHEAP, MID):
            check_cap(cap)
            path = judge_path(ds, g, j)
            done = json.loads(path.read_text()) if path.exists() else {}
            todo = [(t, k) for t, k in items if f"{t}|{k}" not in done or done[f"{t}|{k}"].get("api_error")]
            print(f"[{ds}] {SHORT[j]} judges {SHORT[g]}: {len(todo)} programs", flush=True)
            lock = threading.Lock()

            def work(item):
                tid, k = item
                prompt = (f"Specification:\n{spec_text(ds, tasks[tid])}\n\nCandidate solution:\n```python\n"
                          f"{smp[tid][k]['solution']}\n```\n\nIs this solution fully correct for ALL valid inputs allowed by "
                          "the specification, including edge cases? Think briefly about possible failure cases, then end "
                          "with exactly one line: VERDICT: CORRECT or VERDICT: INCORRECT")
                try:
                    r = call_openrouter(j, prompt, key, temperature=0.0, max_tokens=600)
                    m = _VERDICT.findall(r["text"])
                    rec = {"verdict": m[-1].upper() if m else "UNPARSED", "cost": r["cost"]}
                except Exception as e:
                    rec = {"verdict": "ERROR", "cost": 0.0, "api_error": str(e)[:150]}
                with lock:
                    done[f"{tid}|{k}"] = rec

            with cf.ThreadPoolExecutor(workers) as ex:
                for i, _ in enumerate(ex.map(work, todo), 1):
                    if i % 100 == 0:                      # checkpoint (survives sleep / interruption)
                        with lock:
                            path.write_text(json.dumps(done))
            path.write_text(json.dumps(done))
            print(f"  saved {path.name}  cost ${sum(r['cost'] for r in done.values()):.4f}  "
                  f"errors={sum(1 for r in done.values() if r.get('api_error'))}", flush=True)


def rejudge_truncated(ds: str, workers: int, cap: float, max_tokens: int = 1500):
    """Gemini judge replies were often cut off by max_tokens=600 before the verdict line (verdict UNPARSED,
    counted as a rejection). Re-ask exactly those items with a larger limit. At temperature 0 this is equivalent
    to having used the larger limit for every item: replies that finished within 600 tokens are unaffected.
    The original verdict is kept as verdict_600."""
    key = os.environ["OPENROUTER_API_KEY"]
    tasks = {t["task_id"]: t for t in load_tasks(ds)}
    for g in MODELS:
        smp = load_samples(ds, g, N_SAMPLES)
        for j in (CHEAP, MID):
            path = judge_path(ds, g, j)
            done = json.loads(path.read_text())
            todo = [key_ for key_, v in done.items() if v["verdict"] in ("UNPARSED", "ERROR") and "verdict_600" not in v]
            if not todo:
                continue
            check_cap(cap)
            print(f"[{ds}] re-judge {SHORT[j]} on {SHORT[g]}: {len(todo)} truncated/unparsed replies (max_tokens={max_tokens})", flush=True)
            lock = threading.Lock()

            def work(key_):
                tid, k = key_.split("|"); k = int(k)
                prompt = (f"Specification:\n{spec_text(ds, tasks[tid])}\n\nCandidate solution:\n```python\n"
                          f"{smp[tid][k]['solution']}\n```\n\nIs this solution fully correct for ALL valid inputs allowed by "
                          "the specification, including edge cases? Think briefly about possible failure cases, then end "
                          "with exactly one line: VERDICT: CORRECT or VERDICT: INCORRECT")
                try:
                    r = call_openrouter(j, prompt, key, temperature=0.0, max_tokens=max_tokens)
                    m = _VERDICT.findall(r["text"])
                    rec = {"verdict": m[-1].upper() if m else "UNPARSED", "cost": done[key_]["cost"] + r["cost"]}
                except Exception as e:
                    return
                with lock:
                    rec["verdict_600"] = done[key_]["verdict"]; done[key_] = rec

            with cf.ThreadPoolExecutor(workers) as ex:
                for i, _ in enumerate(ex.map(work, todo), 1):
                    if i % 100 == 0:
                        with lock:
                            path.write_text(json.dumps(done))
                    if i % 400 == 0:
                        check_cap(cap)
            path.write_text(json.dumps(done))
            vs = [v["verdict"] for v in done.values()]
            print(f"  saved {path.name}: CORRECT={vs.count('CORRECT')} INCORRECT={vs.count('INCORRECT')} still-unparsed={vs.count('UNPARSED')}", flush=True)


# ── C ───────────────────────────────────────────────────────────────────────
def greedy_path(ds, m):
    return OUT / f"{ds}__{slug(m)}__greedy.jsonl"


def greedy_gen(ds: str, workers: int, cap: float):
    key = os.environ["OPENROUTER_API_KEY"]
    tasks = load_tasks(ds)
    for m in MODELS:
        check_cap(cap)
        path = greedy_path(ds, m)
        done = {}
        if path.exists():
            for l in path.read_text().splitlines():
                r = json.loads(l)
                if not r.get("api_error"):
                    done[r["task_id"]] = r
        todo = [t for t in tasks if t["task_id"] not in done]
        print(f"[{ds}] greedy {SHORT[m]}: {len(todo)} to generate", flush=True)
        lock = threading.Lock()

        def work(t):
            try:
                r = call_openrouter(m, make_prompt(ds, t), key, temperature=0.0)
                rec = {"task_id": t["task_id"], "solution": extract_code(r["text"]), "cost": r["cost"], "latency": r["latency"]}
            except Exception as e:
                rec = {"task_id": t["task_id"], "solution": "", "cost": 0.0, "latency": 0.0, "api_error": str(e)[:200]}
            with lock:
                done[t["task_id"]] = rec

        with cf.ThreadPoolExecutor(workers) as ex:
            list(ex.map(work, todo))
        order = {t["task_id"]: i for i, t in enumerate(tasks)}
        with open(path, "w") as f:
            for r in sorted(done.values(), key=lambda r: order[r["task_id"]]):
                f.write(json.dumps(r) + "\n")
        print(f"  saved {path.name} cost ${sum(r['cost'] for r in done.values()):.4f} "
              f"errors={sum(1 for r in done.values() if r.get('api_error'))}", flush=True)


def greedy_eval(ds: str, parallel: int):
    for m in MODELS:
        p = greedy_path(ds, m)
        res = p.with_name(p.stem + "_eval_results.json")
        if res.exists():
            res.unlink()
        r = subprocess.run([sys.executable, "-m", "evalplus.evaluate", ds, "--samples", str(p), "--parallel", str(parallel)],
                           env=env(), capture_output=True, text=True)
        print(f"[{ds}] greedy eval {SHORT[m]}: " + " | ".join(l for l in (r.stdout + r.stderr).splitlines() if "pass@1" in l))


# ── analysis ────────────────────────────────────────────────────────────────
def boot(stat, recs, seed):
    rng = random.Random(seed); n = len(recs)
    d = sorted(stat([recs[rng.randrange(n)] for _ in range(n)]) for _ in range(B))
    return stat(recs), d[int(.025 * B)], d[int(.975 * B)]


def J(R, key):
    cr = sum(r[key][0] for r in R); w = sum(r[key][1] for r in R); fr = sum(r[key][2] for r in R); c = sum(r[key][3] for r in R)
    return (cr / w if w else 0) - (fr / c if c else 0)


def matrix(ds: str, kind: str):
    tasks = [t["task_id"] for t in load_tasks(ds)]
    st = {g: load_status(ds, g, N_SAMPLES) for g in MODELS}
    if kind == "tests":
        pr = json.loads((OUT / f"{ds}__test_passrates_3x3.json").read_text())
        verifiers = MODELS
        def acc(g, v, t, k):
            x = (pr[g][v].get(t) or [None] * N_SAMPLES)[k]
            return x is not None and x >= TEST_PASS_THRESHOLD
    else:
        jd = {(g, v): json.loads(judge_path(ds, g, v).read_text()) for g in MODELS for v in (CHEAP, MID)}
        verifiers = [CHEAP, MID]
        def acc(g, v, t, k):
            return jd[(g, v)].get(f"{t}|{k}", {}).get("verdict") == "CORRECT"
    recs = []
    for t in tasks:
        r = {}
        for g in MODELS:
            for v in verifiers:
                cr = w = fr = c = 0
                for k in range(N_SAMPLES):
                    b, p = st[g][t][k]
                    if not b:
                        continue
                    a = acc(g, v, t, k)
                    if p: c += 1; fr += (not a)
                    else: w += 1; cr += (not a)
                r[(g, v)] = (cr, w, fr, c)
        recs.append(r)
    out = {}
    for g in MODELS:
        for v in verifiers:
            cr = sum(r[(g, v)][0] for r in recs); w = sum(r[(g, v)][1] for r in recs)
            fr = sum(r[(g, v)][2] for r in recs); c = sum(r[(g, v)][3] for r in recs)
            e = {"self": g == v, "catch": round(cr / w, 8), "frr": round(fr / c, 8), "J": round(cr / w - fr / c, 8),
                 "rej_prec": round(cr / (cr + fr), 8) if cr + fr else None, "n_wrong": w}
            if g != v and g in verifiers:
                e["dJ_vs_self"] = [round(x, 8) for x in boot(lambda R: J(R, (g, v)) - J(R, (g, g)), recs, 10 * MODELS.index(g) + MODELS.index(v))]
            out[f"{SHORT[g]}→{SHORT[v]}"] = e
    return out


def greedy_analyze(ds: str):
    tasks = [t["task_id"] for t in load_tasks(ds)]
    st, cost = {}, {}
    for m in MODELS:
        ev = json.loads(greedy_path(ds, m).with_name(greedy_path(ds, m).stem + "_eval_results.json").read_text())["eval"]
        st[m] = {t: (ev[t][0]["base_status"] == "pass", ev[t][0]["base_status"] == "pass" and ev[t][0]["plus_status"] == "pass") for t in tasks}
        cost[m] = {json.loads(l)["task_id"]: json.loads(l)["cost"] for l in greedy_path(ds, m).read_text().splitlines()}
    res = {SHORT[m]: {"success": round(sum(st[m][t][1] for t in tasks) / len(tasks), 8),
                      "cost_per_1k": round(sum(cost[m].values()) / len(tasks) * 1000, 8)} for m in MODELS}
    s = fa = c = 0
    per = []
    for t in tasks:
        ch = STRONG
        for m in MODELS:
            c += cost[m][t]
            if st[m][t][0]:
                ch = m; break
        b, p = st[ch][t]; s += p; fa += (b and not p); per.append(p)
    n = len(tasks)
    res["Cascade"] = {"success": round(s / n, 8), "cost_per_1k": round(c / n * 1000, 8), "false_accept": round(fa / n, 8)}
    for m, seed in ((STRONG, 5), (CHEAP, 6), (MID, 7)):   # paired cascade − each single model
        dif = [per[i] - st[m][t][1] for i, t in enumerate(tasks)]
        rng = random.Random(seed); d = sorted(sum(dif[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
        key = "cascade_minus_haiku" if m == STRONG else f"cascade_minus_{SHORT[m].lower()}"
        res[key] = [round(sum(dif) / n, 8), round(d[int(.025 * B)], 8), round(d[int(.975 * B)], 8)]
    return res


def analyze():
    out = {}
    for ds in ("humaneval", "mbpp"):
        r = {}
        if (OUT / f"{ds}__test_passrates_3x3.json").exists():
            r["tests_3x3"] = matrix(ds, "tests")
        if all(judge_path(ds, g, j).exists() for g in (MID, STRONG) for j in (CHEAP, MID)):
            r["judge_3x2"] = matrix(ds, "judge")
        if all(greedy_path(ds, m).with_name(greedy_path(ds, m).stem + "_eval_results.json").exists() for m in MODELS):
            r["greedy"] = greedy_analyze(ds)
        out[ds] = r
        print(f"\n====== {ds.upper()}+ ======")
        for kind in ("tests_3x3", "judge_3x2"):
            if kind in r:
                print(kind)
                for k, v in r[kind].items():
                    dj = v.get("dJ_vs_self")
                    print(f"  {k:22s} {'SELF ' if v['self'] else 'cross'} catch {v['catch']*100:5.1f} FRR {v['frr']*100:5.1f} "
                          f"J {v['J']*100:+5.1f} rejprec {v['rej_prec'] if v['rej_prec'] is None else round(v['rej_prec']*100,1)}"
                          + (f"  ΔJ {dj[0]*100:+5.1f} [{dj[1]*100:+5.1f},{dj[2]*100:+5.1f}]" if dj else ""))
        if "greedy" in r:
            print("greedy:", json.dumps(r["greedy"]))
    (OUT / "extend_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved → {OUT / 'extend_summary.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["haiku_tests", "runtests_all", "judge_more", "rejudge_truncated", "greedy_gen", "greedy_eval", "analyze"])
    ap.add_argument("--ds", nargs="+", default=["humaneval", "mbpp"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cap", type=float, default=4.5)
    a = ap.parse_args()
    for ds in (a.ds if a.step != "analyze" else []):
        if a.step == "haiku_tests":
            check_cap(a.cap); gen_tests(ds, [STRONG], a.workers)
        elif a.step == "runtests_all":
            runtests_all(ds, a.workers)
        elif a.step == "judge_more":
            judge_more(ds, a.workers, a.cap)
        elif a.step == "rejudge_truncated":
            rejudge_truncated(ds, a.workers, a.cap)
        elif a.step == "greedy_gen":
            greedy_gen(ds, a.workers, a.cap)
        elif a.step == "greedy_eval":
            greedy_eval(ds, 4)
    if a.step == "analyze":
        analyze()
