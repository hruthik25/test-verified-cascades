"""
bench/retry_baselines.py — retry / budget-matched baselines from existing generations (no API calls).

Is the cascade's gain due to model diversity, or just to extra attempts? Every strategy below uses the
same rule as the main cascade: try a sequence of programs, accept the first that passes the base tests,
pay for every call, and fall back to the last program if none passes. A "retry" of the same model uses a
different independent sample of that model: attempt j of run k uses sample (k + j) mod 5.

    python -m bench.retry_baselines
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.crosscheck_bench import CHEAP, MID, STRONG  # noqa: E402
from bench.evalplus_bench import OUT  # noqa: E402
from bench.verify_bench import N_SAMPLES, load_samples, load_status  # noqa: E402

G, M, H = CHEAP, MID, STRONG
STRATEGIES = {
    "Gemini": [G],
    "Gemini x2": [G, G],
    "Gemini x3": [G, G, G],
    "Gemini x4": [G, G, G, G],
    "Gemini x5": [G, G, G, G, G],
    "Gemini -> Haiku": [G, H],
    "Gemini x2 -> Haiku": [G, G, H],
    "Gemini -> GPT-4o-mini -> Haiku (cascade)": [G, M, H],
    "Haiku": [H],
    "Haiku x2": [H, H],
    "Haiku x3": [H, H, H],
}
REF = "Gemini -> GPT-4o-mini -> Haiku (cascade)"
B = 10_000


def run_strategy(seq, smp, st, t, k):
    """returns (correct, cost, false_accept, calls)"""
    cost, used = 0.0, {}
    for j, m in enumerate(seq):
        idx = (k + used.get(m, 0)) % N_SAMPLES
        used[m] = used.get(m, 0) + 1
        cost += smp[m][t][idx]["cost"]
        base_ok, correct = st[m][t][idx]
        if base_ok:
            return correct, cost, (not correct), j + 1
    return correct, cost, False, len(seq)   # fallback: last program, not accepted by the verifier


def boot(vals, seed):
    r = random.Random(seed); n = len(vals)
    d = sorted(sum(vals[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(sum(vals) / n, 8), round(d[int(.025 * B)], 8), round(d[int(.975 * B)], 8)]


def analyze(ds):
    smp = {m: load_samples(ds, m, N_SAMPLES) for m in (G, M, H)}
    st = {m: load_status(ds, m, N_SAMPLES) for m in (G, M, H)}
    tasks = sorted(st[G])
    per = {}   # name -> per-task (succ, cost, fa, calls) averaged over k
    for name, seq in STRATEGIES.items():
        rows = []
        for t in tasks:
            rs = [run_strategy(seq, smp, st, t, k) for k in range(N_SAMPLES)]
            rows.append([sum(x[i] for x in rs) / N_SAMPLES for i in range(4)])
        per[name] = rows
    out = {}
    for si, (name, rows) in enumerate(per.items()):
        n = len(rows)
        e = {"success": round(sum(r[0] for r in rows) / n, 8), "cost_per_1k": round(sum(r[1] for r in rows) / n * 1000, 8),
             "false_accept": round(sum(r[2] for r in rows) / n, 8), "mean_calls": round(sum(r[3] for r in rows) / n, 8)}
        if name != REF:
            e["cascade_minus_this"] = boot([a[0] - b[0] for a, b in zip(per[REF], rows)], 500 + si)
        out[name] = e
    return out


def main():
    res = {ds: analyze(ds) for ds in ("humaneval", "mbpp")}
    for ds, r in res.items():
        print(f"\n===== {ds.upper()}+ =====")
        print(f"{'strategy':44s} {'succ%':>6s} {'$/1k':>7s} {'FA%':>6s} {'calls':>6s}   cascade − this [95% CI]")
        for name, e in r.items():
            d = e.get("cascade_minus_this")
            ds_ = f"{d[0]*100:+5.1f} [{d[1]*100:+5.1f},{d[2]*100:+5.1f}]" if d else ""
            print(f"{name:44s} {e['success']*100:6.1f} {e['cost_per_1k']:7.3f} {e['false_accept']*100:6.1f} {e['mean_calls']:6.2f}   {ds_}")
    (OUT / "retry_baselines.json").write_text(json.dumps(res, indent=2))
    print(f"\nsaved → {OUT / 'retry_baselines.json'}")


if __name__ == "__main__":
    main()
