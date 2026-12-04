"""
bench/test_validity.py — how often are model-written tests themselves wrong? (no API calls)

Runs the benchmark's reference solution against every model-written assertion. An assertion the reference
solution fails is an invalid test (wrong expected value, exact equality on floats, a spec misreading, ...).
Reports, per test author: share of valid assertions, share of tasks on which the reference solution would pass
the test verifier (>= 80% of assertions), and the share of invalid assertions whose expected value is a float.

    python -m bench.test_validity
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.crosscheck_bench import CHEAP, MID, STRONG, TEST_PASS_THRESHOLD  # noqa: E402
from bench.evalplus_bench import OUT, load_tasks, slug  # noqa: E402

SHORT = {CHEAP: "Gemini", MID: "GPT-4o-mini", STRONG: "Haiku"}
REF_FAIL = {"HumanEval/32", "Mbpp/255"}   # reference solution fails its own Plus tests in our environment

_RUNNER = r'''
import sys, json, signal
d = json.load(open(sys.argv[1]))
class TO(Exception): pass
def alarm(*a): raise TO()
signal.signal(signal.SIGALRM, alarm)
g = {}
try:
    signal.setitimer(signal.ITIMER_REAL, 5.0); exec(compile(d["code"], "solution", "exec"), g); signal.setitimer(signal.ITIMER_REAL, 0)
    ok = True
except BaseException:
    signal.setitimer(signal.ITIMER_REAL, 0); ok = False
bits = []
for t in d["tests"]:
    if not ok:
        bits.append(0); continue
    try:
        signal.setitimer(signal.ITIMER_REAL, 2.0); exec(compile(t, "test", "exec"), dict(g)); signal.setitimer(signal.ITIMER_REAL, 0); bits.append(1)
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0); bits.append(0)
print("RES" + json.dumps(bits))
'''
FLOAT = re.compile(r"==\s*.*\d\.\d")


def reference_code(t: dict) -> str:
    sol = t["canonical_solution"]
    return sol if f"def {t['entry_point']}" in sol else t["prompt"] + sol


def run(code: str, tests: list[str]) -> list[int]:
    if not tests:
        return []
    with tempfile.TemporaryDirectory() as d:
        dp, rp = Path(d, "d.json"), Path(d, "r.py")
        dp.write_text(json.dumps({"code": code, "tests": tests})); rp.write_text(_RUNNER)
        try:
            out = subprocess.run([sys.executable, "-I", str(rp), str(dp)], cwd=d, capture_output=True, text=True, timeout=120).stdout
        except subprocess.TimeoutExpired:
            return [0] * len(tests)
    for line in out.splitlines():
        if line.startswith("RES"):
            return json.loads(line[3:])
    return [0] * len(tests)


def analyze(ds: str) -> dict:
    tasks = {t["task_id"]: t for t in load_tasks(ds)}
    res = {}
    for a in (CHEAP, MID, STRONG):
        tests = {json.loads(l)["task_id"]: json.loads(l)["tests"]
                 for l in (OUT / f"{ds}__tests_by__{slug(a)}.jsonl").read_text().splitlines()}
        ids = [t for t in tasks if t not in REF_FAIL]
        with cf.ThreadPoolExecutor(8) as ex:
            bits = dict(zip(ids, ex.map(lambda t: run(reference_code(tasks[t]), tests[t]), ids)))
        n_ass = sum(len(b) for b in bits.values()); n_ok = sum(sum(b) for b in bits.values())
        bad = [tests[t][i] for t in ids for i, x in enumerate(bits[t]) if not x]
        accepted = sum(1 for t in ids if bits[t] and sum(bits[t]) / len(bits[t]) >= TEST_PASS_THRESHOLD)
        all_ok = sum(1 for t in ids if bits[t] and all(bits[t]))
        res[SHORT[a]] = {"tasks": len(ids), "assertions": n_ass, "valid_assertion_rate": round(n_ok / n_ass, 8),
                         "reference_accepted_rate": round(accepted / len(ids), 8), "all_valid_task_rate": round(all_ok / len(ids), 8),
                         "invalid_with_float_expected": round(sum(bool(FLOAT.search(x)) for x in bad) / max(len(bad), 1), 8)}
        print(f"[{ds}] tests by {SHORT[a]:12s}: valid assertions {n_ok/n_ass*100:5.1f}%  reference passes verifier on "
              f"{accepted/len(ids)*100:5.1f}% of tasks  all-valid tasks {all_ok/len(ids)*100:5.1f}%  "
              f"float-valued among invalid {res[SHORT[a]]['invalid_with_float_expected']*100:4.1f}%", flush=True)
    return res


def main():
    out = {ds: analyze(ds) for ds in ("humaneval", "mbpp")}
    (OUT / "test_validity.json").write_text(json.dumps(out, indent=2))
    print(f"saved → {OUT / 'test_validity.json'}")


if __name__ == "__main__":
    main()
