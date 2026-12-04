# When Do Test-Verified LLM Cascades Fail?

**Correlated Errors and Cross-Model Verification for Code Generation**

Hruthik Vurukonda · 2026

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24648470.svg)](https://doi.org/10.5281/zenodo.24648470) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/) [![Docker](https://img.shields.io/badge/reproduce-Docker-2496ED.svg)](#reproduce-the-results-no-api-key-no-cost)

**[Paper (PDF)](paper/main.pdf)** · **[Zenodo record](https://doi.org/10.5281/zenodo.24648470)** · **[Reproduce](#reproduce-the-results-no-api-key-no-cost)** · **[Cite](#citation)**

---

A cascade answers with a cheap language model and escalates to a stronger one only when the program fails its tests. This repository holds the code, all raw model generations and the analysis scripts for a study of **when such cascades fail**, on HumanEval+ and MBPP+ with the official EvalPlus evaluator.

**Cascade studied:** Gemini 2.5 Flash-Lite → GPT-4o-mini → Claude Haiku 4.5, escalating when a program fails the original benchmark tests.

## Key findings

| | HumanEval+ | MBPP+ |
|---|---|---|
| Accuracy, cascade vs. always Claude Haiku 4.5 | 91.1% vs. 89.1% | 80.4% vs. 78.8% |
| Cost advantage of the cascade | **6.2× cheaper** | **4.6× cheaper** |
| Cascade false accepts (passes original tests, fails expanded tests) | 6.0% of runs | 15.1% of runs |

1. **Cheap cascades match the strong model at a fraction of the cost.** The accuracy differences are not statistically significant (p = 0.29 and 0.18); the lower confidence bounds rule out losses larger than 1.2 and 0.6 points.
2. **Weak tests are the failure mode.** In a controlled experiment that changes only the verifier's tests, about three extra tests per task cut MBPP+ false accepts from **14.1% to 6.2%**. With that small boost (about 3 extra tests per task on MBPP+, 19 on HumanEval+), the cascade becomes **significantly more accurate** than always using Haiku 4.5 on both benchmarks (+3.1 and +3.3 points) while staying 3.2× and 5.9× cheaper.
3. **A model cannot check itself.** Errors are correlated within a model: two wrong programs from the same model behave identically on probe inputs in **72–81%** of cases on MBPP+, versus **54–59%** across models. Self-consistency therefore does not repair false accepts at reasonable cost, while agreement with a *different* model detects more errors.
4. **Detecting errors is not fixing them.** Most programs these checks reject are in fact correct, so better detection does not raise end-to-end accuracy. **Verifier precision under correlated errors** is the main open problem.

<p align="center">
  <img src="paper/figures/cost_accuracy.png" width="780" alt="Accuracy versus cost for single models, the cascade, self-consistency and an oracle router on HumanEval+ and MBPP+">
  <br><em>Accuracy vs. cost (log scale), 95% task-clustered bootstrap intervals, five samples per task.</em>
</p>

<p align="center">
  <img src="paper/figures/test_strength.png" width="780" alt="False accepts fall and accuracy rises as the verifier gets more tests">
  <br><em>Giving the verifier more tests: false accepts fall (left) and accuracy rises above always using Haiku 4.5 (right). Held-out evaluation, 20 random splits.</em>
</p>

## Reproduce the results (no API key, no cost)

Every number and figure in the paper is recomputed from the saved generations; no model is called.

```bash
git clone https://github.com/hruthik25/test-verified-cascades.git
cd test-verified-cascades
docker build -t cascades .
docker run --rm cascades            # runs reproduce.sh
```

Or locally with Python 3.11: `pip install -r requirements.txt && bash reproduce.sh`.

The official EvalPlus release files (HumanEval+ v0.1.10, MBPP+ v0.2.0; Apache-2.0) are included gzipped in `bench/data/evalplus/`. Experiments were run on macOS with the EvalPlus memory limit disabled (`EVALPLUS_MAX_MEMORY_BYTES=-1`); the Dockerfile sets the same value. Re-running the evaluation itself on another machine can change a handful of verdicts on tests close to their time limit (see the paper, Sec. 5).

### Re-running generation (paid)

Generation calls OpenRouter and needs `OPENROUTER_API_KEY`. Model outputs and prices change over time, so new generations will not match the saved ones exactly; the saved files are the data the paper reports.

```bash
python -m bench.evalplus_bench generate --dataset humaneval
python -m bench.verify_bench evaluate --dataset humaneval
```

Total API cost for all experiments in the paper was about $8.

## Repository contents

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

## Safety note

EvalPlus executes model-generated code. Its guard is not a security sandbox; run it in a container.

## Citation

```bibtex
@misc{vurukonda2026cascades,
  title     = {When Do Test-Verified {LLM} Cascades Fail? Correlated Errors and Cross-Model Verification for Code Generation},
  author    = {Vurukonda, Hruthik},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24648470}
}
```

## License

MIT (code). Benchmark data belong to their original authors (EvalPlus, HumanEval, MBPP).
