"""
bench/evalplus_bench.py — CortexFlux routing on public benchmarks (HumanEval+ / MBPP+).

Why these benchmarks: EvalPlus (Liu et al., NeurIPS 2023) showed the ORIGINAL
HumanEval/MBPP tests are weak — many solutions pass them yet fail ~80x more
"Plus" tests. That is exactly a cheap-but-leaky verifier, so:

  verifier (what a deployed cascade can run) = original "base" tests
  score    (ground truth)                    = base + Plus tests  ("plus_status")

Scoring uses the OFFICIAL EvalPlus evaluator (`python -m evalplus.evaluate`),
so numbers are comparable with the EvalPlus leaderboard.

Steps (each resumable):
  python -m bench.evalplus_bench generate --dataset humaneval     # paid (OpenRouter)
  python -m bench.evalplus_bench evaluate --dataset humaneval     # local, free
  python -m bench.evalplus_bench analyze  --dataset humaneval     # tables + 95% CIs

Data: bench/data/evalplus/{HumanEvalPlus,MbppPlus}.jsonl (official release files).
macOS note: EvalPlus' Linux memory rlimit fails on Darwin → we set
EVALPLUS_MAX_MEMORY_BYTES=-1. EvalPlus' guard is not a security sandbox; model
code runs locally.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.code_bench import call_openrouter, extract_code  # noqa: E402  (retries/backoff)

DATA = ROOT / "bench" / "data" / "evalplus"
OUT = ROOT / "bench" / "results" / "evalplus"
DATASETS = {"humaneval": DATA / "HumanEvalPlus.jsonl", "mbpp": DATA / "MbppPlus.jsonl"}
DEFAULT_MODELS = ["google/gemini-2.5-flash-lite", "openai/gpt-4o-mini", "anthropic/claude-haiku-4.5"]


def slug(model: str) -> str:
    return model.replace("/", "__")


def sample_path(ds: str, model: str, k: int) -> Path:
    """Sample 0 keeps the original file name; extra samples get a __s{k} suffix."""
    return OUT / (f"{ds}__{slug(model)}.jsonl" if k == 0 else f"{ds}__{slug(model)}__s{k}.jsonl")


def load_tasks(ds: str) -> list[dict]:
    return [json.loads(l) for l in DATASETS[ds].read_text().splitlines() if l.strip()]


def make_prompt(ds: str, t: dict) -> str:
    if ds == "humaneval":
        return ("Complete the following Python function. Return the complete function (including the "
                "signature and any imports it needs) in a single ```python code block, with no tests.\n\n"
                f"```python\n{t['prompt']}```")
    return ("Solve the following problem in Python. Return only the complete solution (imports and the "
            f"function `{t['entry_point']}`) in a single ```python code block, with no tests.\n\n{t['prompt']}")


def env() -> dict:
    return {**os.environ, "EVALPLUS_MAX_MEMORY_BYTES": "-1",
            "HUMANEVAL_OVERRIDE_PATH": str(DATASETS["humaneval"]), "MBPP_OVERRIDE_PATH": str(DATASETS["mbpp"])}


# ── generate ────────────────────────────────────────────────────────────────
def generate(ds: str, models: list[str], workers: int, limit: int | None, samples: int = 1):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY not set")
    tasks = load_tasks(ds)[:limit] if limit else load_tasks(ds)
    OUT.mkdir(parents=True, exist_ok=True)
    for m, k in [(m, k) for k in range(samples) for m in models]:
        path = sample_path(ds, m, k)
        done = {}
        if path.exists():
            for l in path.read_text().splitlines():
                r = json.loads(l)
                if not r.get("api_error"):
                    done[r["task_id"]] = r
        todo = [t for t in tasks if t["task_id"] not in done]
        print(f"[{ds}] {m} sample {k}: {len(done)} cached, {len(todo)} to generate", flush=True)
        lock = threading.Lock()

        def work(t):
            try:
                resp = call_openrouter(m, make_prompt(ds, t), key)
                rec = {"task_id": t["task_id"], "solution": extract_code(resp["text"]),
                       "cost": resp["cost"], "latency": resp["latency"]}
            except Exception as e:  # keep going; recorded and retried on the next run
                rec = {"task_id": t["task_id"], "solution": "", "cost": 0.0, "latency": 0.0,
                       "api_error": str(e)[:200]}
            with lock:
                done[t["task_id"]] = rec
            return rec

        errors = 0
        with cf.ThreadPoolExecutor(workers) as ex:
            for i, rec in enumerate(ex.map(work, todo), 1):
                errors += bool(rec.get("api_error"))
                if i % 25 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  errors={errors}", flush=True)
        order = {t["task_id"]: i for i, t in enumerate(load_tasks(ds))}
        with open(path, "w") as f:
            for r in sorted(done.values(), key=lambda r: order[r["task_id"]]):
                f.write(json.dumps(r) + "\n")
        cost = sum(r["cost"] for r in done.values())
        print(f"  saved {path.name}  total cost ${cost:.4f}  api_errors={sum(1 for r in done.values() if r.get('api_error'))}")


# ── evaluate (official EvalPlus) ───────────────────────────────────────────
def evaluate(ds: str, models: list[str], parallel: int):
    for m in models:
        samples = OUT / f"{ds}__{slug(m)}.jsonl"
        if not samples.exists():
            print(f"skip {m}: no samples"); continue
        res = samples.with_name(samples.stem + "_eval_results.json")
        if res.exists():
            res.unlink()  # re-evaluate (samples may have changed)
        print(f"[{ds}] evaluating {m} …", flush=True)
        p = subprocess.run([sys.executable, "-m", "evalplus.evaluate", ds, "--samples", str(samples),
                            "--parallel", str(parallel)], env=env(), capture_output=True, text=True)
        tail = [l for l in (p.stdout + p.stderr).splitlines() if "pass@1" in l or "base tests" in l or "extra tests" in l]
        print("  " + " | ".join(tail[-4:]))


# ── analyze ─────────────────────────────────────────────────────────────────
def load_run(ds: str, m: str) -> dict:
    samples = {json.loads(l)["task_id"]: json.loads(l) for l in (OUT / f"{ds}__{slug(m)}.jsonl").read_text().splitlines()}
    ev = json.loads((OUT / f"{ds}__{slug(m)}_eval_results.json").read_text())["eval"]
    out = {}
    for tid, rows in ev.items():
        r = rows[0]
        s = samples.get(tid, {})
        out[tid] = {"base": r["base_status"] == "pass", "plus": r["plus_status"] == "pass" and r["base_status"] == "pass",
                    "cost": s.get("cost", 0.0), "latency": s.get("latency", 0.0), "api_error": bool(s.get("api_error"))}
    return out


def strategies(runs: dict, models: list[str], tids: list[str]) -> dict:
    rows = {f"single:{m}": [] for m in models} | {"cascade": [], "oracle": []}
    for tid in tids:
        r = {m: runs[m][tid] for m in models}
        for m in models:
            rows[f"single:{m}"].append((r[m]["plus"], r[m]["cost"], r[m]["latency"], False, m))
        cost = lat = 0.0
        chosen = models[-1]
        for m in models:
            cost += r[m]["cost"]; lat += r[m]["latency"]
            if r[m]["base"]:
                chosen = m; break
        fa = r[chosen]["base"] and not r[chosen]["plus"]
        rows["cascade"].append((r[chosen]["plus"], cost, lat, fa, chosen))
        good = [m for m in models if r[m]["plus"]]
        o = good[0] if good else models[-1]
        rows["oracle"].append((bool(good), r[o]["cost"], r[o]["latency"], False, o))
    return rows


def bootstrap(vals: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(vals)
    means = sorted(sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def analyze(ds: str, models: list[str]):
    runs = {m: load_run(ds, m) for m in models}
    tids = [t for t in runs[models[0]] if all(t in runs[m] and not runs[m][t]["api_error"] for m in models)]
    excluded = len(runs[models[0]]) - len(tids)
    rows = strategies(runs, models, tids)
    summary = {"dataset": ds, "n_tasks": len(tids), "excluded_api_errors": excluded, "models": models,
               "per_model_base_vs_plus": {}, "strategies": {}}
    for m in models:
        b = sum(runs[m][t]["base"] for t in tids) / len(tids)
        p = sum(runs[m][t]["plus"] for t in tids) / len(tids)
        summary["per_model_base_vs_plus"][m] = {"base_pass@1": round(b, 8), "plus_pass@1": round(p, 8),
                                                 "passes_base_fails_plus": round(b - p, 8)}
    for name, rs in rows.items():
        succ = [float(x[0]) for x in rs]; cost = [x[1] for x in rs]
        lo, hi = bootstrap(succ)
        summary["strategies"][name] = {
            "success": round(sum(succ) / len(rs), 8), "success_95ci": [round(lo, 8), round(hi, 8)],
            "avg_cost_usd": round(sum(cost) / len(rs), 7),
            "avg_latency_s": round(sum(x[2] for x in rs) / len(rs), 8),
            "false_accept_rate": round(sum(x[3] for x in rs) / len(rs), 8),
            "model_mix": {m: sum(1 for x in rs if x[4] == m) for m in models}}
    path = OUT / f"{ds}__summary.json"
    path.write_text(json.dumps(summary, indent=2))
    print(f"\n{ds.upper()}+  ({len(tids)} tasks; {excluded} excluded for API errors)")
    print(f"{'strategy':40s} {'success (95% CI)':>24s} {'$/1k tasks':>11s} {'false acc.':>10s}")
    for name, s in summary["strategies"].items():
        ci = f"{s['success']*100:.1f} ({s['success_95ci'][0]*100:.1f}–{s['success_95ci'][1]*100:.1f})"
        print(f"{name:40s} {ci:>24s} {s['avg_cost_usd']*1000:>11.3f} {s['false_accept_rate']*100:>9.1f}%")
    print("\nbase vs plus (EvalPlus effect):")
    for m, v in summary["per_model_base_vs_plus"].items():
        print(f"  {m:36s} base {v['base_pass@1']*100:.1f}%  plus {v['plus_pass@1']*100:.1f}%")
    print(f"saved → {path}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["generate", "evaluate", "analyze", "all"])
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS), help="comma list, cheapest first")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--parallel", type=int, default=4, help="EvalPlus evaluation processes")
    ap.add_argument("--limit", type=int, default=None, help="first N tasks only (smoke test)")
    ap.add_argument("--samples", type=int, default=1, help="independent samples per task per model")
    a = ap.parse_args(argv)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    if a.step in ("generate", "all"):
        generate(a.dataset, models, a.workers, a.limit, a.samples)
    if a.step in ("evaluate", "all"):
        evaluate(a.dataset, models, a.parallel)
    if a.step in ("analyze", "all"):
        analyze(a.dataset, models)


if __name__ == "__main__":
    main()
