"""
bench/ops_metrics.py — latency and stability metrics from existing runs (no API calls).

Latency: per-call wall-clock latency recorded at generation time (OpenRouter, Nov 2026).
  Cascade latency = sum of latencies of the tiers actually called (tiers run sequentially)
  + measured base-test execution time for each verified program.
Stability: run-to-run spread of success over the 5 sample indices, per-task flip rate,
  tier-usage distribution, empty/failed generations.
"""

from __future__ import annotations

import json
import random
import statistics as stats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.test_strength import _init, _CTX  # noqa: E402  (sets EvalPlus env)
from bench.crosscheck_bench import CHEAP, MID, STRONG  # noqa: E402
from bench.evalplus_bench import OUT  # noqa: E402
from bench.verify_bench import N_SAMPLES, load_samples, load_status  # noqa: E402

MODELS = [CHEAP, MID, STRONG]
SHORT = {CHEAP: "Gemini", MID: "GPT-4o-mini", STRONG: "Haiku"}
N_TIMING = 300


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]


def summ(xs):
    return {"mean": round(stats.mean(xs), 8), "median": round(pct(xs, .5), 8), "p90": round(pct(xs, .9), 8),
            "p99": round(pct(xs, .99), 8), "n": len(xs)}


def base_check_time(ds, smp):
    """Wall-clock time to run a program on the base tests with the EvalPlus checker (sequential)."""
    from evalplus.evaluate import check_correctness
    _init(ds)
    rng = random.Random(0)
    keys = [(m, t, k) for m in MODELS for t in smp[m] for k in range(N_SAMPLES)]
    times = []
    for m, t, k in rng.sample(keys, N_TIMING):
        p = _CTX["probs"][t]
        t0 = time.perf_counter()
        check_correctness(ds, 0, p, smp[m][t][k]["solution"], _CTX["exp"][t], base_only=True, fast_check=True)
        times.append(time.perf_counter() - t0)
    return times


def run(ds):
    smp = {m: load_samples(ds, m, N_SAMPLES) for m in MODELS}
    st = {m: load_status(ds, m, N_SAMPLES) for m in MODELS}
    tasks = sorted(st[CHEAP])
    chk = base_check_time(ds, smp)
    chk_mean = stats.mean(chk)

    lat = {SHORT[m]: summ([smp[m][t][k]["latency"] for t in tasks for k in range(N_SAMPLES)]) for m in MODELS}
    empty = {SHORT[m]: sum(not (smp[m][t][k].get("solution") or "").strip() for t in tasks for k in range(N_SAMPLES)) for m in MODELS}

    casc_lat, tier_use = [], {SHORT[m]: 0 for m in MODELS}
    tier_use["none passed (fallback)"] = 0
    calls = []
    for t in tasks:
        for k in range(N_SAMPLES):
            L, n = 0.0, 0
            for m in MODELS:
                L += smp[m][t][k]["latency"] + chk_mean; n += 1
                if st[m][t][k][0]:
                    tier_use[SHORT[m]] += 1; break
            else:
                tier_use["none passed (fallback)"] += 1
            casc_lat.append(L); calls.append(n)
    N = len(tasks) * N_SAMPLES
    tier_use = {k: round(v / N, 8) for k, v in tier_use.items()}

    # stability: success per run index k, for each single model and the cascade
    def casc_ok(t, k):
        for m in MODELS:
            if st[m][t][k][0]:
                return st[m][t][k][1]
        return st[STRONG][t][k][1]
    per_run = {SHORT[m]: [sum(st[m][t][k][1] for t in tasks) / len(tasks) for k in range(N_SAMPLES)] for m in MODELS}
    per_run["Cascade"] = [sum(casc_ok(t, k) for t in tasks) / len(tasks) for k in range(N_SAMPLES)]
    stability = {}
    for name, xs in per_run.items():
        if name == "Cascade":
            outs = {t: [casc_ok(t, k) for k in range(N_SAMPLES)] for t in tasks}
        else:
            m = [mm for mm in MODELS if SHORT[mm] == name][0]
            outs = {t: [st[m][t][k][1] for k in range(N_SAMPLES)] for t in tasks}
        flip = sum(0 < sum(v) < N_SAMPLES for v in outs.values()) / len(tasks)
        stability[name] = {"success_per_run": [round(x * 100, 1) for x in xs], "mean": round(stats.mean(xs) * 100, 2),
                           "sd_across_runs": round(stats.stdev(xs) * 100, 2), "range": round((max(xs) - min(xs)) * 100, 2),
                           "tasks_flipping_across_runs": round(flip, 8)}
    return {"latency_s": {**lat, "Cascade (incl. base-test checks)": summ(casc_lat)},
            "base_check_time_s": summ(chk), "mean_model_calls_cascade": round(stats.mean(calls), 8),
            "tier_answering": tier_use, "empty_generations": empty, "stability": stability}


def main():
    res = {ds: run(ds) for ds in ("humaneval", "mbpp")}
    for ds, r in res.items():
        print(f"\n======== {ds.upper()}+ ========")
        print("LATENCY (s):")
        for k, v in r["latency_s"].items():
            print(f"  {k:34s} mean {v['mean']:6.2f}  median {v['median']:6.2f}  p90 {v['p90']:6.2f}  p99 {v['p99']:6.2f}")
        print(f"  base-test check: {r['base_check_time_s']}")
        print(f"  mean model calls per task (cascade): {r['mean_model_calls_cascade']}")
        print("TIER ANSWERING:", r["tier_answering"])
        print("EMPTY GENERATIONS:", r["empty_generations"])
        print("STABILITY (success % per run | SD | range | % tasks flipping):")
        for k, v in r["stability"].items():
            print(f"  {k:12s} {v['success_per_run']}  SD {v['sd_across_runs']:.2f}  range {v['range']:.1f}  flip {v['tasks_flipping_across_runs']*100:.1f}%")
    (OUT / "ops_metrics.json").write_text(json.dumps(res, indent=2))
    print(f"\nsaved → {OUT / 'ops_metrics.json'}")


if __name__ == "__main__":
    main()
