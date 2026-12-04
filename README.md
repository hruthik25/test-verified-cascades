# When Do Test-Verified LLM Cascades Fail?

Code, raw generations and analysis scripts for the paper
**"When Do Test-Verified LLM Cascades Fail? Correlated Errors and Cross-Model Verification for Code Generation"**
(Hruthik Vurukonda). Preprint: [doi.org/10.5281/zenodo.24648470](https://doi.org/10.5281/zenodo.24648470).

## What is here

| Path | Contents |
|---|---|
| `bench/evalplus_bench.py` | Generation (OpenRouter) and official EvalPlus evaluation |
| `bench/verify_bench.py` | Cascade, single-model and self-consistency strategies (Table 1, Sec. 6) |
| `bench/crosscheck_bench.py` | Model-written tests and LLM judge verifiers (Sec. 8) |
| `bench/correlation_analysis.py`, `bench/review2_analysis.py` | Error dependence, task-matched control, Youden's J, rejection precision (Sec. 7-8) |
| `bench/test_strength.py` | Controlled verifier-strength experiment, incl. independent per-test audit (Sec. 5) |
| `bench/extend_bench.py` | 3x3 test matrix, 3x2 judge matrix, greedy decoding |
| `bench/retry_baselines.py` | Same-model retry baselines (Table 3) |
| `bench/ops_metrics.py` | Latency and stability (Table 2) |
| `bench/multiplicity.py` | Holm-adjusted significance for comparison families |
| `bench/test_validity.py` | Reference solutions run against model-written tests |
| `bench/stats.py` | Task-clustered bootstrap, sign-flip and McNemar tests |
| `bench/results/evalplus/` | All raw generations (with per-call cost and latency), evaluation results, judge verdicts, model-written tests, summaries |
| `bench/data/evalplus/per_test__*.jsonl` | Per-test outcomes of every program on every base and Plus test |
| `paper/` | LaTeX source, figures and figure script |

## Reproduce the paper's numbers (no API key, no cost)

```bash
docker build -t cascades .
docker run --rm cascades            # runs reproduce.sh
```

or locally with Python 3.11: `pip install -r requirements.txt && bash reproduce.sh`.

The official EvalPlus release files (HumanEval+ v0.1.10, MBPP+ v0.2.0; Apache-2.0) are included gzipped in `bench/data/evalplus/`.
Experiments were run on macOS with the EvalPlus memory limit disabled (`EVALPLUS_MAX_MEMORY_BYTES=-1`); the
Dockerfile sets the same value. Re-running the evaluation itself on another machine can change a handful of
verdicts on tests close to their time limit (see the paper, Sec. 5).

## Re-running generation (paid)

Generation calls OpenRouter and needs `OPENROUTER_API_KEY`. Model outputs and prices change over time, so new
generations will not match the saved ones exactly; the saved files are the data the paper reports.

```bash
python -m bench.evalplus_bench generate --dataset humaneval
python -m bench.verify_bench evaluate --dataset humaneval
```

Total API cost for all experiments in the paper was about $8.

## Safety note

EvalPlus executes model-generated code. Its guard is not a security sandbox; run it in a container.

## Citation

```bibtex
@misc{vurukonda2026cascades,
  title  = {When Do Test-Verified {LLM} Cascades Fail? Correlated Errors and Cross-Model Verification for Code Generation},
  author = {Vurukonda, Hruthik},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.24648470}
}
```

## License

MIT (code). Benchmark data belong to their original authors (EvalPlus, HumanEval, MBPP).
