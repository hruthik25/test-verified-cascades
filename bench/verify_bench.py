"""
bench/verify_bench.py — better verification for model cascades (HumanEval+ / MBPP+).

Question: the cascade in evalplus_bench.py accepts a cheap model's answer when it
passes the ORIGINAL tests, and that verifier is leaky (7.9% / 16.1% false
accepts). Can we verify better without ground truth?

Verifiers compared (none of them sees the Plus tests or any expected output
beyond the original tests the model is allowed to know about):

  base          answer passes the original HumanEval/MBPP tests (baseline)
  consistency@τ sample 5 answers from the model; among those passing the original
                tests, group answers whose *behaviour* is identical on the
                original inputs + type-aware mutations of them (differential
                testing, cf. CodeT / AutoMix / EvalPlus input mutation). Accept
                the largest group if it has ≥ τ members; else escalate.

Ground truth = official EvalPlus base+plus status of the chosen sample.

Steps:
  python -m bench.verify_bench evaluate --dataset humaneval   # official EvalPlus on all 5 samples
  python -m bench.verify_bench behavior --dataset humaneval   # run samples on mutated inputs (local)
  python -m bench.verify_bench analyze  --dataset humaneval   # strategies, 95% CIs, τ sweep
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.evalplus_bench import (DEFAULT_MODELS, OUT, bootstrap, env, load_tasks,  # noqa: E402
                                  sample_path, slug)

N_SAMPLES = 5


# ── samples & official evaluation ──────────────────────────────────────────
def load_samples(ds: str, m: str, n: int) -> dict:
    """samples[task_id][k] = record"""
    out: dict = {}
    for k in range(n):
        p = sample_path(ds, m, k)
        if not p.exists():
            raise SystemExit(f"missing {p.name} — run evalplus_bench generate --samples {n}")
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out.setdefault(r["task_id"], {})[k] = r
    return out


def combined_path(ds: str, m: str, n: int) -> Path:
    return OUT / f"{ds}__{slug(m)}__all{n}.jsonl"


def evaluate(ds: str, models: list[str], n: int, parallel: int):
    order = [t["task_id"] for t in load_tasks(ds)]
    for m in models:
        smp = load_samples(ds, m, n)
        path = combined_path(ds, m, n)
        with open(path, "w") as f:                      # per task, samples in k order
            for tid in order:
                for k in range(n):
                    f.write(json.dumps({"task_id": tid, "solution": smp[tid][k]["solution"]}) + "\n")
        res = path.with_name(path.stem + "_eval_results.json")
        if res.exists():
            res.unlink()
        print(f"[{ds}] evaluating {m} × {n} samples …", flush=True)
        p = subprocess.run([sys.executable, "-m", "evalplus.evaluate", ds, "--samples", str(path),
                            "--parallel", str(parallel)], env=env(), capture_output=True, text=True)
        tail = [l for l in (p.stdout + p.stderr).splitlines() if "pass@" in l or "tests)" in l]
        print("  " + " | ".join(tail[-6:]), flush=True)


def load_status(ds: str, m: str, n: int) -> dict:
    """status[task_id][k] = (base_ok, plus_ok)"""
    ev = json.loads(combined_path(ds, m, n).with_name(combined_path(ds, m, n).stem + "_eval_results.json")
                    .read_text())["eval"]
    return {tid: [(r["base_status"] == "pass", r["base_status"] == "pass" and r["plus_status"] == "pass")
                  for r in rows] for tid, rows in ev.items()}


# ── input mutation (type-aware, deterministic) ─────────────────────────────
def mutate(v, rng: random.Random, depth: int = 0):
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return rng.choice([v + 1, v - 1, v * 2, -v, 0, v + rng.randint(-10, 10)])
    if isinstance(v, float):
        return rng.choice([v * rng.uniform(0.5, 1.5), -v, 0.0, v + 1.0, round(v, 1)])
    if isinstance(v, str):
        if not v:
            return rng.choice(["a", " ", "A1"])
        ops = [lambda s: s[::-1], lambda s: s + s[0], lambda s: s[1:], lambda s: s.upper(), lambda s: s.lower(),
               lambda s: s + " ", lambda s: s[: len(s) // 2] + rng.choice("abcxyzAZ09 ") + s[len(s) // 2:]]
        return rng.choice(ops)(v)
    if isinstance(v, (list, tuple)):
        lst = list(v)
        ops = ["reverse", "dup", "drop", "elem", "shuffle", "sort"]
        if not lst:
            ops = ["empty_keep"]
        op = rng.choice(ops)
        if op == "reverse":
            lst = lst[::-1]
        elif op == "dup":
            lst.append(copy.deepcopy(rng.choice(lst)))
        elif op == "drop":
            lst.pop(rng.randrange(len(lst)))
        elif op == "elem" and depth < 3:
            i = rng.randrange(len(lst))
            lst[i] = mutate(lst[i], rng, depth + 1)
        elif op == "shuffle":
            rng.shuffle(lst)
        elif op == "sort":
            try:
                lst = sorted(lst)
            except TypeError:
                lst = lst[::-1]
        return tuple(lst) if isinstance(v, tuple) else lst
    if isinstance(v, dict) and v:
        d = dict(v)
        k = rng.choice(list(d))
        d[k] = mutate(d[k], rng, depth + 1)
        return d
    return copy.deepcopy(v)


def probe_inputs(task: dict, n_mut: int = 4, cap: int = 40) -> list:
    """Original (public) inputs + mutants. No Plus inputs, no expected outputs."""
    rng = random.Random(task["task_id"])
    base = [list(x) for x in task["base_input"]]
    out = [copy.deepcopy(b) for b in base]
    for b in base:
        for _ in range(n_mut):
            if not b:
                break
            x = copy.deepcopy(b)
            i = rng.randrange(len(x))
            x[i] = mutate(x[i], rng)
            out.append(x)
    return out[:cap]


# ── behaviour signatures ────────────────────────────────────────────────────
_RUNNER = r'''
import sys, json, copy, signal, math, hashlib
data = json.load(open(sys.argv[1]))
def norm(x):
    if isinstance(x, float):
        return "nan" if x != x else round(x, 6)
    if isinstance(x, (list, tuple)):
        return [norm(y) for y in x]
    if isinstance(x, set):
        return sorted((norm(y) for y in x), key=repr)
    if isinstance(x, dict):
        return sorted(((repr(k), norm(v)) for k, v in x.items()), key=lambda kv: kv[0])
    return x if isinstance(x, (int, str, bool, type(None))) else repr(x)
class TO(Exception): pass
def alarm(*a): raise TO()
signal.signal(signal.SIGALRM, alarm)
sigs = []
for code in data["codes"]:
    g = {}
    try:
        signal.setitimer(signal.ITIMER_REAL, 5.0)
        exec(compile(code, "solution", "exec"), g)
        signal.setitimer(signal.ITIMER_REAL, 0)
        f = g[data["entry"]]
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        sigs.append(None); continue
    outs = []
    for inp in data["inputs"]:
        try:
            signal.setitimer(signal.ITIMER_REAL, 1.0)
            r = f(*copy.deepcopy(inp))
            signal.setitimer(signal.ITIMER_REAL, 0)
            outs.append(repr(norm(r)))
        except BaseException as e:
            signal.setitimer(signal.ITIMER_REAL, 0)
            outs.append("EXC:" + type(e).__name__)
    sigs.append(hashlib.sha1("\x1f".join(outs).encode()).hexdigest())
print("SIGS" + json.dumps(sigs))
'''


def run_behavior(codes: list[str], entry: str, inputs: list, timeout: float = 120.0) -> list:
    with tempfile.TemporaryDirectory() as d:
        dp, rp = Path(d, "data.json"), Path(d, "run.py")
        try:
            dp.write_text(json.dumps({"codes": codes, "entry": entry, "inputs": inputs}))
        except (TypeError, ValueError):
            return [None] * len(codes)                  # non-JSON inputs: no signal
        rp.write_text(_RUNNER)
        try:
            out = subprocess.run([sys.executable, "-I", str(rp), str(dp)], cwd=d, capture_output=True,
                                 text=True, timeout=timeout).stdout
        except subprocess.TimeoutExpired:
            return [None] * len(codes)
    for line in out.splitlines():
        if line.startswith("SIGS"):
            return json.loads(line[4:])
    return [None] * len(codes)


def behavior(ds: str, models: list[str], n: int, workers: int):
    tasks = {t["task_id"]: t for t in load_tasks(ds)}
    path = OUT / f"{ds}__behavior{n}.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    for m in models:
        smp = load_samples(ds, m, n)
        todo = [tid for tid in tasks if f"{m}|{tid}" not in cache]
        print(f"[{ds}] behaviour {m}: {len(todo)} tasks", flush=True)

        def work(tid):
            t = tasks[tid]
            return tid, run_behavior([smp[tid][k]["solution"] for k in range(n)], t["entry_point"], probe_inputs(t))

        with cf.ThreadPoolExecutor(workers) as ex:
            for i, (tid, sigs) in enumerate(ex.map(work, todo), 1):
                cache[f"{m}|{tid}"] = sigs
                if i % 100 == 0:
                    print(f"  {i}/{len(todo)}", flush=True)
        path.write_text(json.dumps(cache))
    print(f"saved → {path}")


# ── analysis ────────────────────────────────────────────────────────────────
def consistency_pick(status_t: list, sigs: list, tau: int):
    """Return (accepted, chosen_k)."""
    passing = [k for k, (b, _) in enumerate(status_t) if b]
    if not passing:
        return False, 0
    groups: dict = {}
    for k in passing:
        key = sigs[k] if sigs and sigs[k] is not None else f"unique-{k}"
        groups.setdefault(key, []).append(k)
    best = max(groups.values(), key=lambda g: (len(g), -g[0]))
    return len(best) >= tau, best[0]


def analyze(ds: str, models: list[str], n: int):
    tasks = [t["task_id"] for t in load_tasks(ds)]
    st = {m: load_status(ds, m, n) for m in models}
    smp = {m: load_samples(ds, m, n) for m in models}
    beh = json.loads((OUT / f"{ds}__behavior{n}.json").read_text())
    cost = {m: {t: [smp[m][t][k]["cost"] for k in range(n)] for t in tasks} for m in models}
    out = {"dataset": ds, "n_tasks": len(tasks), "samples": n, "models": models, "strategies": {}}

    def record(name, per_task):  # per_task: list of (success, cost, false_accept)
        succ = [x[0] for x in per_task]
        lo, hi = bootstrap(succ)
        out["strategies"][name] = {"success": round(sum(succ) / len(succ), 8), "success_95ci": [round(lo, 8), round(hi, 8)],
                                   "avg_cost_usd": round(sum(x[1] for x in per_task) / len(per_task), 7),
                                   "false_accept_rate": round(sum(x[2] for x in per_task) / len(per_task), 8)}

    # single models — success averaged over the n independent samples (per task)
    for m in models:
        record(f"single:{m}", [(sum(p for _, p in st[m][t]) / n, sum(cost[m][t]) / n, 0.0) for t in tasks])
    # baseline cascade (original tests) — run once per sample index, averaged
    rows = []
    for t in tasks:
        s = c = fa = 0.0
        for k in range(n):
            chosen = models[-1]
            for m in models:
                c += cost[m][t][k]
                if st[m][t][k][0]:
                    chosen = m; break
            b, p = st[chosen][t][k]
            s += p; fa += (b and not p)
        rows.append((s / n, c / n, fa / n))
    record("cascade:base", rows)
    # consistency cascades at different thresholds
    for tau in range(2, n + 1):
        rows = []
        for t in tasks:
            c = 0.0
            final = None
            for m in models:
                c += sum(cost[m][t])                        # all n samples of this model were drawn
                ok, k = consistency_pick(st[m][t], beh.get(f"{m}|{t}"), tau)
                if ok:
                    final = (st[m][t][k][1], True); break
            if final is None:                               # strongest model: take its best guess
                ok, k = consistency_pick(st[models[-1]][t], beh.get(f"{models[-1]}|{t}"), 1)
                final = (st[models[-1]][t][k][1], False)
            rows.append((float(final[0]), c, float(final[1] and not final[0])))
        record(f"cascade:consistency@{tau}", rows)
    # cost-matched variant: only the cheap model is sampled n times; others once
    for tau in (3, 4):
        rows = []
        for t in tasks:
            cheap = models[0]
            c = sum(cost[cheap][t])
            ok, k = consistency_pick(st[cheap][t], beh.get(f"{cheap}|{t}"), tau)
            if ok:
                rows.append((float(st[cheap][t][k][1]), c, float(not st[cheap][t][k][1]))); continue
            chosen = models[-1]
            for m in models[1:]:
                c += cost[m][t][0]
                if st[m][t][0][0]:
                    chosen = m; break
            b, p = st[chosen][t][0]
            rows.append((float(p), c, float(b and not p)))
        record(f"cascade:cheap-consistency@{tau}", rows)
    # best-of-n selection within one model (no escalation)
    for m in models:
        rows = []
        for t in tasks:
            ok, k = consistency_pick(st[m][t], beh.get(f"{m}|{t}"), 1)
            rows.append((float(st[m][t][k][1]), sum(cost[m][t]), 0.0))
        record(f"vote-of-{n}:{m}", rows)
    # oracle: cheapest model whose sample 0 is truly correct
    rows = []
    for t in tasks:
        good = [m for m in models if st[m][t][0][1]]
        m = good[0] if good else models[-1]
        rows.append((float(bool(good)), cost[m][t][0], 0.0))
    record("oracle(sample0)", rows)

    path = OUT / f"{ds}__verify_summary.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\n{ds.upper()}+  ({len(tasks)} tasks × {n} samples)")
    print(f"{'strategy':44s} {'success (95% CI)':>22s} {'$/1k':>8s} {'false acc.':>10s}")
    for name, s in out["strategies"].items():
        ci = f"{s['success']*100:.1f} ({s['success_95ci'][0]*100:.1f}–{s['success_95ci'][1]*100:.1f})"
        print(f"{name:44s} {ci:>22s} {s['avg_cost_usd']*1000:>8.3f} {s['false_accept_rate']*100:>9.1f}%")
    print(f"saved → {path}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["evaluate", "behavior", "analyze", "all"])
    ap.add_argument("--dataset", choices=["humaneval", "mbpp"], required=True)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    if a.step in ("evaluate", "all"):
        evaluate(a.dataset, models, a.samples, a.parallel)
    if a.step in ("behavior", "all"):
        behavior(a.dataset, models, a.samples, a.workers)
    if a.step in ("analyze", "all"):
        analyze(a.dataset, models, a.samples)


if __name__ == "__main__":
    main()
