#!/usr/bin/env bash
# Re-runs every analysis in the paper from the saved generations (no API calls, no cost).
set -euo pipefail
# official EvalPlus release files (HumanEval+ v0.1.10, MBPP+ v0.2.0), shipped gzipped
for f in bench/data/evalplus/HumanEvalPlus.jsonl bench/data/evalplus/MbppPlus.jsonl; do [ -f "$f" ] || gunzip -k "$f.gz"; done
for ds in humaneval mbpp; do
  python -m bench.verify_bench analyze --dataset $ds      # Table 1, self-consistency (Sec. 4, 6)
  python -m bench.crosscheck_bench analyze --dataset $ds  # verifier comparison (Sec. 8)
done
python -m bench.stats
python -m bench.correlation_analysis
python -m bench.review2_analysis
python -m bench.test_strength analyze
python -m bench.ops_metrics
python -m bench.extend_bench analyze
python -m bench.retry_baselines
python -m bench.multiplicity
python -m bench.test_validity
python -m bench.test_strength analyze_dedup
python paper/make_figures.py
echo "All analyses re-run. Results in bench/results/evalplus/, figures in paper/figures/."
