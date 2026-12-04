"""
bench/code_bench.py — execution-verified cost/quality benchmark for model routing.

For every task × sample, each model in --models is called ONCE. Strategy results
are then derived from those same generations, so comparisons are paired and a
run costs only (#models × #tasks × #samples) calls:

  single:<model>  always use that model
  cascade         try models cheapest→strongest; accept the first answer that
                  passes the PUBLIC tests (what a deployed system can check),
                  else return the last model's answer
  oracle          best possible routing: cheapest model whose answer passes
                  the HIDDEN tests (upper bound for any router)

Scoring uses HIDDEN tests only. Key extra metric for routing research:
  false_accept — the cascade accepted an answer (public tests passed) that
                 fails hidden tests. This is the cost of cheap verification.

Usage:
  python -m bench.code_bench --validate                 # offline: check every
                                                        # reference passes, free
  OPENROUTER_API_KEY=... python -m bench.code_bench --samples 3 \
      --models google/gemini-2.5-flash-lite,openai/gpt-4o-mini,anthropic/claude-3.5-haiku

Safety: model-written code is executed locally in a subprocess (isolated mode,
temp dir, timeout). Only run against models/providers you trust.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.code_tasks import TASKS  # noqa: E402

# claude-3.5-haiku was retired on OpenRouter (HTTP 404); haiku-4.5 is its successor
DEFAULT_MODELS = ["google/gemini-2.5-flash-lite", "openai/gpt-4o-mini", "anthropic/claude-haiku-4.5"]

_RUNNER = '''
import sys, traceback
src = open(sys.argv[1]).read()
tests = {tests!r}
forbid = {forbid!r}
bad = [f for f in forbid if f in src]
if bad:
    print("RESULT", 0, len(tests), "forbidden:" + ",".join(bad)); sys.exit(0)
g = {{}}
try:
    exec(compile(src, "solution.py", "exec"), g)
except Exception as e:
    print("RESULT", 0, len(tests), "load_error:" + type(e).__name__); sys.exit(0)
passed, first = 0, ""
for t in tests:
    try:
        exec(compile(t, "test", "exec"), dict(g)); passed += 1
    except Exception as e:
        first = first or (type(e).__name__ + ":" + str(e)[:80].replace("\\n", " "))
print("RESULT", passed, len(tests), first)
'''


def run_tests(code: str, task: dict, which: str, timeout: float = 30.0) -> dict:
    tests = task["public"] if which == "public" else task["hidden"]
    with tempfile.TemporaryDirectory() as d:
        sol, runner = Path(d, "solution.py"), Path(d, "runner.py")
        sol.write_text(code)
        runner.write_text(_RUNNER.format(tests=tests, forbid=task.get("forbid", [])))
        try:
            out = subprocess.run([sys.executable, "-I", str(runner), str(sol)], cwd=d,
                                 capture_output=True, text=True, timeout=timeout).stdout
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": len(tests), "ok": False, "error": "timeout"}
    m = re.search(r"RESULT (\d+) (\d+) ?(.*)", out)
    if not m:
        return {"passed": 0, "total": len(tests), "ok": False, "error": "no_result"}
    p, n = int(m.group(1)), int(m.group(2))
    return {"passed": p, "total": n, "ok": p == n, "error": m.group(3).strip()}


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def make_prompt(task: dict) -> str:
    examples = "\n".join(task["public"])
    return (f"{task['prompt']}\n\nThe solution must define `{task['func']}`. Example tests:\n"
            f"```python\n{examples}\n```\nReturn only the complete Python solution in one ```python code block.")


def call_openrouter(model: str, prompt: str, key: str, retries: int = 5,
                    temperature: float = 0.7, max_tokens: int = 1500) -> dict:
    """Retries rate limits / server errors with exponential backoff."""
    import urllib.error
    for attempt in range(retries):
        try:
            return _call_openrouter_once(model, prompt, key, temperature, max_tokens)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(30, 2 ** attempt * 2)); continue
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:120]}") from e
        except (TimeoutError, OSError) as e:
            if attempt < retries - 1:
                time.sleep(min(30, 2 ** attempt * 2)); continue
            raise


def _call_openrouter_once(model: str, prompt: str, key: str,
                          temperature: float = 0.7, max_tokens: int = 1500) -> dict:
    import urllib.request
    t0 = time.time()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions", method="POST",
        data=json.dumps({"model": model, "max_tokens": max_tokens, "temperature": temperature,
                         "messages": [{"role": "user", "content": prompt}],
                         "usage": {"include": True}}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode())
    usage = data.get("usage") or {}
    return {"text": data["choices"][0]["message"]["content"] or "",
            "cost": float(usage.get("cost") or 0.0), "latency": time.time() - t0}


def validate() -> bool:
    ok_all = True
    for t in TASKS:
        pub, hid = run_tests(t["reference"], t, "public"), run_tests(t["reference"], t, "hidden")
        ok = pub["ok"] and hid["ok"]
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {t['id']:22s} public {pub['passed']}/{pub['total']}  "
              f"hidden {hid['passed']}/{hid['total']}  {hid['error'] if not ok else ''}")
    return ok_all


def derive(gens: list[dict], models: list[str]) -> dict:
    """gens: one record per (task, sample) with per-model results."""
    strat = {f"single:{m}": [] for m in models} | {"cascade": [], "oracle": []}
    for g in gens:
        r = g["results"]
        for m in models:
            strat[f"single:{m}"].append({"ok": r[m]["hidden_ok"], "cost": r[m]["cost"],
                                         "latency": r[m]["latency"], "model": m, "false_accept": False})
        # cascade: pay for each model tried until public tests pass
        cost = lat = 0.0
        chosen = models[-1]
        for m in models:
            cost += r[m]["cost"]; lat += r[m]["latency"]
            if r[m]["public_ok"]:
                chosen = m
                break
        strat["cascade"].append({"ok": r[chosen]["hidden_ok"], "cost": cost, "latency": lat, "model": chosen,
                                 "false_accept": r[chosen]["public_ok"] and not r[chosen]["hidden_ok"]})
        # oracle: cheapest model that truly solves it
        good = [m for m in models if r[m]["hidden_ok"]]
        m = good[0] if good else models[-1]
        strat["oracle"].append({"ok": bool(good), "cost": r[m]["cost"], "latency": r[m]["latency"],
                                "model": m, "false_accept": False})
    summary = {}
    for name, rows in strat.items():
        n = len(rows)
        summary[name] = {
            "success_rate": round(sum(x["ok"] for x in rows) / n, 4),
            "avg_cost_usd": round(sum(x["cost"] for x in rows) / n, 6),
            "avg_latency_s": round(sum(x["latency"] for x in rows) / n, 3),
            "false_accept_rate": round(sum(x["false_accept"] for x in rows) / n, 4),
            "model_mix": {m: sum(1 for x in rows if x["model"] == m) for m in models},
        }
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true", help="check references only (offline, free)")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS), help="comma list, cheapest first")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--tasks", default="", help="comma list of task ids (default all)")
    ap.add_argument("--out", default="bench/results/code_bench.json")
    args = ap.parse_args(argv)

    if args.validate:
        sys.exit(0 if validate() else 1)

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY not set (use --validate for the free offline check)")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    tasks = [t for t in TASKS if not args.tasks or t["id"] in args.tasks.split(",")]

    gens = []
    for t in tasks:
        for s in range(args.samples):
            rec = {"task": t["id"], "sample": s, "results": {}}
            for m in models:
                try:
                    resp = call_openrouter(m, make_prompt(t), key)
                    code = extract_code(resp["text"])
                    pub, hid = run_tests(code, t, "public"), run_tests(code, t, "hidden")
                    rec["results"][m] = {"public_ok": pub["ok"], "hidden_ok": hid["ok"],
                                         "hidden_passed": hid["passed"], "hidden_total": hid["total"],
                                         "error": hid["error"], "cost": resp["cost"], "latency": resp["latency"]}
                except Exception as e:
                    rec["results"][m] = {"public_ok": False, "hidden_ok": False, "hidden_passed": 0,
                                         "hidden_total": len(t["hidden"]), "api_error": True,
                                         "error": f"api:{str(e)[:80]}", "cost": 0.0, "latency": 0.0}
                r = rec["results"][m]
                print(f"{t['id']:20s} s{s} {m:32s} public={'✓' if r['public_ok'] else '✗'} "
                      f"hidden={r['hidden_passed']}/{r['hidden_total']} ${r['cost']:.5f} {r['error'][:40]}")
            gens.append(rec)

    # An API outage is not a wrong answer: exclude (task, sample) pairs where any model call failed
    bad = [g for g in gens if any(r.get("api_error") for r in g["results"].values())]
    if bad:
        print(f"excluding {len(bad)}/{len(gens)} task-samples with API errors from scoring")
    scored = [g for g in gens if g not in bad]
    if not scored:
        sys.exit("all calls failed — check the model ids and API key")
    summary = derive(scored, models)
    summary["_meta"] = {"scored_task_samples": len(scored), "excluded_api_errors": len(bad)}
    print(json.dumps(summary, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"models": models, "summary": summary, "generations": gens}, indent=2))
    print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
