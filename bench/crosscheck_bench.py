"""
bench/crosscheck_bench.py — does a DIFFERENT model verify better than the SAME model?

Hypothesis (from verify_bench): self-consistency fails because a model's errors are
correlated across its own samples. If so, verification by another model family
should catch more of the cheap model's wrong answers than self-verification.

Candidate answers: the cheap tier (Gemini 2.5 Flash-Lite), 5 samples per task.
Every verifier sees only the spec and public information — never Plus tests or outputs.

Verifiers (each in SELF and CROSS form; thresholds fixed in advance):
  agree   — cand's behaviour on original+mutated inputs equals another sample's
            SELF:  another Gemini sample (≈ self-consistency, from verify_bench)
            CROSS: the GPT-4o-mini sample with the same index        (free: reuses data)
  tests   — a model writes ~10 assert tests from the spec (no solution shown);
            accept if the candidate passes ≥ 80% of them
            SELF: tests by Gemini   CROSS: tests by GPT-4o-mini
  judge   — a model reads spec + code, answers VERDICT: CORRECT/INCORRECT
            SELF: Gemini judges     CROSS: GPT-4o-mini judges

All verifiers also require the original (base) tests to pass, as in the baseline cascade.
Cascade: cheap tier accepted if verifier says yes; else GPT-4o-mini (base tests);
else Claude Haiku 4.5. Costs include every call made (generation + verification).

Steps:
  python -m bench.crosscheck_bench tests   --dataset humaneval   # paid, ~542 calls total per author
  python -m bench.crosscheck_bench runtests --dataset humaneval  # local
  python -m bench.crosscheck_bench judge   --dataset humaneval   # paid
  python -m bench.crosscheck_bench analyze --dataset humaneval
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.code_bench import call_openrouter, extract_code  # noqa: E402
from bench.evalplus_bench import OUT, bootstrap, load_tasks, slug  # noqa: E402
from bench.verify_bench import N_SAMPLES, load_samples, load_status  # noqa: E402

CHEAP, MID, STRONG = "google/gemini-2.5-flash-lite", "openai/gpt-4o-mini", "anthropic/claude-haiku-4.5"
SELF_V, CROSS_V = CHEAP, MID
TEST_PASS_THRESHOLD = 0.8          # fixed before seeing results


def spec_text(ds: str, t: dict) -> str:
    return t["prompt"] if ds == "humaneval" else f"{t['prompt']}\nFunction name: {t['entry_point']}"


# ── model-written tests ─────────────────────────────────────────────────────
def gen_tests(ds: str, authors: list[str], workers: int):
    key = os.environ["OPENROUTER_API_KEY"]
    tasks = load_tasks(ds)
    for a in authors:
        path = OUT / f"{ds}__tests_by__{slug(a)}.jsonl"
        done = {json.loads(l)["task_id"]: json.loads(l) for l in path.read_text().splitlines()} if path.exists() else {}
        todo = [t for t in tasks if t["task_id"] not in done or done[t["task_id"]].get("api_error")]
        print(f"[{ds}] tests by {a}: {len(todo)} to generate", flush=True)

        def work(t):
            prompt = (f"Here is the specification of a Python function `{t['entry_point']}`:\n\n{spec_text(ds, t)}\n\n"
                      f"Write 10 independent test assertions for it, one per line, each of the form\n"
                      f"assert {t['entry_point']}(...) == <expected>\n"
                      "Cover typical cases AND tricky edge cases (empty inputs, boundaries, duplicates, negatives, "
                      "ties, unusual types allowed by the spec). Make sure every expected value is exactly correct "
                      "according to the specification. Do NOT write the function itself. Output only a ```python code block.")
            try:
                r = call_openrouter(a, prompt, key, temperature=0.0, max_tokens=1200)
                code = extract_code(r["text"])
                tests = [l.strip() for l in code.splitlines() if l.strip().startswith("assert ")][:15]
                return {"task_id": t["task_id"], "tests": tests, "cost": r["cost"]}
            except Exception as e:
                return {"task_id": t["task_id"], "tests": [], "cost": 0.0, "api_error": str(e)[:150]}

        with cf.ThreadPoolExecutor(workers) as ex:
            for rec in ex.map(work, todo):
                done[rec["task_id"]] = rec
        with open(path, "w") as f:
            for t in tasks:
                f.write(json.dumps(done[t["task_id"]]) + "\n")
        print(f"  saved {path.name}  cost ${sum(r['cost'] for r in done.values()):.4f}  "
              f"errors={sum(1 for r in done.values() if r.get('api_error'))}  "
              f"avg tests/task={sum(len(r['tests']) for r in done.values())/len(done):.1f}", flush=True)


_TEST_RUNNER = r'''
import sys, json, signal
d = json.load(open(sys.argv[1]))
class TO(Exception): pass
def alarm(*a): raise TO()
signal.signal(signal.SIGALRM, alarm)
res = []
for code in d["codes"]:
    g = {}
    try:
        signal.setitimer(signal.ITIMER_REAL, 5.0); exec(compile(code, "solution", "exec"), g); signal.setitimer(signal.ITIMER_REAL, 0)
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0); res.append(0.0); continue
    ok = 0
    for t in d["tests"]:
        try:
            signal.setitimer(signal.ITIMER_REAL, 2.0); exec(compile(t, "test", "exec"), dict(g)); signal.setitimer(signal.ITIMER_REAL, 0); ok += 1
        except BaseException:
            signal.setitimer(signal.ITIMER_REAL, 0)
    res.append(ok / len(d["tests"]) if d["tests"] else None)
print("RES" + json.dumps(res))
'''


def run_tests_on_samples(codes: list[str], tests: list[str]) -> list:
    if not tests:
        return [None] * len(codes)
    with tempfile.TemporaryDirectory() as d:
        dp, rp = Path(d, "d.json"), Path(d, "r.py")
        dp.write_text(json.dumps({"codes": codes, "tests": tests})); rp.write_text(_TEST_RUNNER)
        try:
            out = subprocess.run([sys.executable, "-I", str(rp), str(dp)], cwd=d, capture_output=True,
                                 text=True, timeout=180).stdout
        except subprocess.TimeoutExpired:
            return [0.0] * len(codes)
    for line in out.splitlines():
        if line.startswith("RES"):
            return json.loads(line[3:])
    return [0.0] * len(codes)


def runtests(ds: str, authors: list[str], workers: int):
    tasks = [t["task_id"] for t in load_tasks(ds)]
    smp = load_samples(ds, CHEAP, N_SAMPLES)
    out = {}
    for a in authors:
        tests = {json.loads(l)["task_id"]: json.loads(l)["tests"]
                 for l in (OUT / f"{ds}__tests_by__{slug(a)}.jsonl").read_text().splitlines()}

        def work(tid):
            return tid, run_tests_on_samples([smp[tid][k]["solution"] for k in range(N_SAMPLES)], tests[tid])

        with cf.ThreadPoolExecutor(workers) as ex:
            out[a] = dict(ex.map(work, tasks))
        print(f"[{ds}] ran tests by {a} on {CHEAP} samples", flush=True)
    (OUT / f"{ds}__test_passrates.json").write_text(json.dumps(out))


# ── LLM judge ───────────────────────────────────────────────────────────────
_VERDICT = re.compile(r"VERDICT:\s*(CORRECT|INCORRECT)", re.I)


def judge(ds: str, judges: list[str], workers: int):
    key = os.environ["OPENROUTER_API_KEY"]
    tasks = {t["task_id"]: t for t in load_tasks(ds)}
    smp = load_samples(ds, CHEAP, N_SAMPLES)
    st = load_status(ds, CHEAP, N_SAMPLES)
    todo_items = [(tid, k) for tid in tasks for k in range(N_SAMPLES) if st[tid][k][0]]   # only base-passing answers
    for j in judges:
        path = OUT / f"{ds}__judge_by__{slug(j)}.json"
        done = json.loads(path.read_text()) if path.exists() else {}
        todo = [(tid, k) for tid, k in todo_items if f"{tid}|{k}" not in done or done[f"{tid}|{k}"].get("api_error")]
        print(f"[{ds}] judge {j}: {len(todo)} answers to judge", flush=True)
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
                v = m[-1].upper() if m else "UNPARSED"
                rec = {"verdict": v, "cost": r["cost"]}
            except Exception as e:
                rec = {"verdict": "ERROR", "cost": 0.0, "api_error": str(e)[:150]}
            with lock:
                done[f"{tid}|{k}"] = rec

        with cf.ThreadPoolExecutor(workers) as ex:
            list(ex.map(work, todo))
        path.write_text(json.dumps(done))
        vs = [r["verdict"] for r in done.values()]
        print(f"  saved {path.name}  cost ${sum(r['cost'] for r in done.values()):.4f}  "
              f"CORRECT={vs.count('CORRECT')} INCORRECT={vs.count('INCORRECT')} other={len(vs)-vs.count('CORRECT')-vs.count('INCORRECT')}", flush=True)


# ── analysis ────────────────────────────────────────────────────────────────
def analyze(ds: str):
    tasks = [t["task_id"] for t in load_tasks(ds)]
    st = {m: load_status(ds, m, N_SAMPLES) for m in (CHEAP, MID, STRONG)}
    smp = {m: load_samples(ds, m, N_SAMPLES) for m in (CHEAP, MID, STRONG)}
    beh = json.loads((OUT / f"{ds}__behavior{N_SAMPLES}.json").read_text())
    pr = json.loads((OUT / f"{ds}__test_passrates.json").read_text())
    tcost = {a: {json.loads(l)["task_id"]: json.loads(l)["cost"] for l in (OUT / f"{ds}__tests_by__{slug(a)}.jsonl").read_text().splitlines()}
             for a in (SELF_V, CROSS_V)}
    jd = {j: json.loads((OUT / f"{ds}__judge_by__{slug(j)}.json").read_text()) for j in (SELF_V, CROSS_V)}

    def sig(m, t, k):
        s = beh.get(f"{m}|{t}")
        return s[k] if s else None

    # verifier(t, k) -> (accept: bool, extra_cost: float), applied only if cheap base passed
    def v_base(t, k):
        return True, 0.0

    def v_agree_self(t, k):
        a = sig(CHEAP, t, k)
        others = [sig(CHEAP, t, j) for j in range(N_SAMPLES) if j != k and st[CHEAP][t][j][0]]
        return (a is not None and a in others), sum(smp[CHEAP][t][j]["cost"] for j in range(N_SAMPLES) if j != k)

    def v_agree_cross(t, k):
        a, b = sig(CHEAP, t, k), sig(MID, t, k)
        return (a is not None and a == b and st[MID][t][k][0]), smp[MID][t][k]["cost"]

    def v_tests(author):
        def f(t, k):
            r = pr[author].get(t)
            p = r[k] if r else None
            return (p is not None and p >= TEST_PASS_THRESHOLD), tcost[author][t] / N_SAMPLES  # tests shared by 5 samples
        return f

    def v_judge(j):
        def f(t, k):
            r = jd[j].get(f"{t}|{k}", {})
            return r.get("verdict") == "CORRECT", r.get("cost", 0.0)
        return f

    verifiers = {"base tests only (baseline)": v_base,
                 "agree — SELF (another Gemini sample)": v_agree_self,
                 "agree — CROSS (GPT-4o-mini sample)": v_agree_cross,
                 "tests ≥80% — SELF (Gemini-written)": v_tests(SELF_V),
                 "tests ≥80% — CROSS (GPT-4o-mini-written)": v_tests(CROSS_V),
                 "judge — SELF (Gemini)": v_judge(SELF_V),
                 "judge — CROSS (GPT-4o-mini)": v_judge(CROSS_V)}
    out = {"dataset": ds, "n_tasks": len(tasks), "samples": N_SAMPLES, "verifiers": {}}
    for name, v in verifiers.items():
        rows, v_tp = [], {"acc_correct": 0, "correct": 0, "acc_wrong": 0, "wrong": 0}
        for t in tasks:
            for k in range(N_SAMPLES):
                cost = smp[CHEAP][t][k]["cost"]
                b, p = st[CHEAP][t][k]
                if b:
                    ok, extra = v(t, k)
                    cost += extra
                    v_tp["correct" if p else "wrong"] += 1
                    if ok:
                        v_tp["acc_correct" if p else "acc_wrong"] += 1
                        rows.append((float(p), cost, float(not p), 0.0)); continue
                cost += smp[MID][t][k]["cost"]
                if st[MID][t][k][0]:
                    mb, mp = st[MID][t][k]
                    rows.append((float(mp), cost, float(not mp), 1.0)); continue
                cost += smp[STRONG][t][k]["cost"]
                rows.append((float(st[STRONG][t][k][1]), cost, 0.0, 1.0))
        n = len(rows)
        per_task = [sum(r[0] for r in rows[i * N_SAMPLES:(i + 1) * N_SAMPLES]) / N_SAMPLES for i in range(len(tasks))]
        lo, hi = bootstrap(per_task)
        out["verifiers"][name] = {
            "success": round(sum(r[0] for r in rows) / n, 8), "success_95ci": [round(lo, 8), round(hi, 8)],
            "avg_cost_usd": round(sum(r[1] for r in rows) / n, 7),
            "false_accept_rate": round(sum(r[2] for r in rows) / n, 8),
            "escalation_rate": round(sum(r[3] for r in rows) / n, 8),
            # verifier quality on cheap answers that pass base tests
            "keeps_correct (TPR)": round(v_tp["acc_correct"] / max(v_tp["correct"], 1), 8),
            "lets_wrong_through (FPR)": round(v_tp["acc_wrong"] / max(v_tp["wrong"], 1), 8),
            "cheap_wrong_but_base_pass": v_tp["wrong"]}
    path = OUT / f"{ds}__crosscheck_summary.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\n{ds.upper()}+ — verifying {CHEAP} answers ({len(tasks)} tasks × {N_SAMPLES} samples)")
    print(f"{'verifier':44s} {'success (95% CI)':>22s} {'$/1k':>7s} {'FA':>6s} {'esc':>6s} {'keeps✓':>7s} {'lets✗':>7s}")
    for name, s in out["verifiers"].items():
        ci = f"{s['success']*100:.1f} ({s['success_95ci'][0]*100:.1f}–{s['success_95ci'][1]*100:.1f})"
        print(f"{name:44s} {ci:>22s} {s['avg_cost_usd']*1000:>7.3f} {s['false_accept_rate']*100:>5.1f}% "
              f"{s['escalation_rate']*100:>5.1f}% {s['keeps_correct (TPR)']*100:>6.1f}% {s['lets_wrong_through (FPR)']*100:>6.1f}%")
    print(f"(wrong-but-base-passing cheap answers: {out['verifiers']['base tests only (baseline)']['cheap_wrong_but_base_pass']})")
    print(f"saved → {path}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tests", "runtests", "judge", "analyze", "all"])
    ap.add_argument("--dataset", choices=["humaneval", "mbpp"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.step in ("tests", "all"):
        gen_tests(a.dataset, [SELF_V, CROSS_V], a.workers)
    if a.step in ("runtests", "all"):
        runtests(a.dataset, [SELF_V, CROSS_V], 4)
    if a.step in ("judge", "all"):
        judge(a.dataset, [SELF_V, CROSS_V], a.workers)
    if a.step in ("analyze", "all"):
        analyze(a.dataset)


if __name__ == "__main__":
    main()
