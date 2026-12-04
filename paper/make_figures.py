"""paper/make_figures.py — build all paper figures from bench/results (no API calls).

    python paper/make_figures.py   →  paper/figures/*.pdf
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results" / "evalplus"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 200, "savefig.bbox": "tight", "font.family": "serif"})
NAMES = {"single:google/gemini-2.5-flash-lite": ("Gemini 2.5 Flash-Lite", "o", "#7f7f7f"),
         "single:openai/gpt-4o-mini": ("GPT-4o-mini", "s", "#7f7f7f"),
         "single:anthropic/claude-haiku-4.5": ("Claude Haiku 4.5", "D", "#7f7f7f"),
         "cascade:base": ("Cascade (base tests)", "*", "#1f77b4"),
         "cascade:consistency@5": ("Cascade + self-consistency 5/5", "P", "#d62728"),
         "oracle(sample0)": ("Oracle router", "X", "#2ca02c")}


def fig_cost_accuracy():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
    for ax, ds, title in zip(axes, ("humaneval", "mbpp"), ("HumanEval+", "MBPP+")):
        s = json.loads((RES / f"{ds}__verify_summary.json").read_text())["strategies"]
        for key, (label, marker, color) in NAMES.items():
            v = s[key]
            x, y = v["avg_cost_usd"] * 1000, v["success"] * 100
            lo, hi = v["success_95ci"]
            ax.errorbar(x, y, yerr=[[y - lo * 100], [hi * 100 - y]], fmt=marker, color=color, ms=6 if marker != "*" else 9,
                        capsize=2, lw=0.8, label=label)
        ax.set_xscale("log"); ax.set_xlabel("Cost per 1,000 tasks (USD, log scale)"); ax.set_title(title)
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Success on base+Plus tests (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.28), frameon=False)
    fig.savefig(OUT / "cost_accuracy.pdf"); fig.savefig(OUT / "cost_accuracy.png"); plt.close(fig)


def fig_cross_vs_self():
    st = json.loads((RES / "significance_tests.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for ax, ds, title in zip(axes, ("humaneval", "mbpp"), ("HumanEval+", "MBPP+")):
        c2 = st[ds]["C2_cross_vs_self"]
        vs = ["agree", "judge", "tests"]
        labels = ["Behavioural\nagreement", "LLM judge", "Model-written\ntests"]
        xs = range(len(vs))
        selfv = [c2[v]["caught_self"] * 100 for v in vs]
        crossv = [c2[v]["caught_cross"] * 100 for v in vs]
        b1 = ax.bar([x - 0.18 for x in xs], selfv, 0.36, color="#bbbbbb", label="Same model (Gemini)")
        b2 = ax.bar([x + 0.18 for x in xs], crossv, 0.36, color="#1f77b4", label="Different model (GPT-4o-mini)")
        for x, v in zip(xs, vs):
            # significant only if McNemar (Holm) AND the task-clustered bootstrap CI agree
            p, lo = c2[v]["p_holm"], c2[v]["caught_diff_95ci"][0]
            star = ("***" if p < 0.001 else "**" if p < 0.01 else "*") if (p < 0.05 and lo > 0) else "n.s."
            ax.text(x, max(selfv[x], crossv[x]) + 3, star, ha="center", fontsize=7)
        ax.set_xticks(list(xs)); ax.set_xticklabels(labels); ax.set_ylim(0, 100)
        ax.set_title(f"{title} (n={c2['agree']['n_wrong']} wrong answers)"); ax.grid(axis="y", alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Wrong answers caught (%)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.savefig(OUT / "cross_vs_self.pdf"); fig.savefig(OUT / "cross_vs_self.png"); plt.close(fig)


def fig_false_accepts():
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    for ds, title, color in (("humaneval", "HumanEval+", "#1f77b4"), ("mbpp", "MBPP+", "#ff7f0e")):
        s = json.loads((RES / f"{ds}__verify_summary.json").read_text())["strategies"]
        keys = ["cascade:base"] + [f"cascade:consistency@{t}" for t in (2, 3, 4, 5)]
        xs = [s[k]["avg_cost_usd"] * 1000 for k in keys]
        ys = [s[k]["false_accept_rate"] * 100 for k in keys]
        ax.plot(xs, ys, "-o", color=color, ms=3, lw=1, label=title)
        ax.annotate("base", (xs[0], ys[0]), textcoords="offset points", xytext=(4, 3), fontsize=6)
        ax.annotate("5/5", (xs[-1], ys[-1]), textcoords="offset points", xytext=(4, 3), fontsize=6)
    ax.set_xlabel("Cost per 1,000 tasks (USD)"); ax.set_ylabel("False accepts (%)")
    ax.set_title("Self-consistency: cost vs. false accepts"); ax.grid(alpha=0.3, lw=0.4); ax.legend(frameon=False)
    fig.savefig(OUT / "consistency_tradeoff.pdf"); fig.savefig(OUT / "consistency_tradeoff.png"); plt.close(fig)


def fig_test_strength():
    d = json.loads((RES / "test_strength_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for ds, title, color in (("humaneval", "HumanEval+", "#1f77b4"), ("mbpp", "MBPP+", "#ff7f0e")):
        r = d[ds]; keys = list(r["cascade"])
        xs = [r["mean_extra_tests"][k] for k in keys]
        fa = [r["cascade"][k]["false_accept"] for k in keys]
        sc = [r["cascade"][k]["success"] for k in keys]
        axes[0].errorbar(xs, [v[0] * 100 for v in fa], yerr=[[(v[0] - v[1]) * 100 for v in fa], [(v[2] - v[0]) * 100 for v in fa]],
                         fmt="-o", ms=3, lw=1, capsize=2, color=color, label=title)
        axes[1].errorbar(xs, [v[0] * 100 for v in sc], yerr=[[(v[0] - v[1]) * 100 for v in sc], [(v[2] - v[0]) * 100 for v in sc]],
                         fmt="-o", ms=3, lw=1, capsize=2, color=color, label=f"Cascade, {title}")
        h = r["single_models_heldout_success"]["anthropic/claude-haiku-4.5"] * 100
        axes[1].axhline(h, color=color, ls="--", lw=0.8, label=f"Haiku 4.5 alone, {title}")
    for ax in axes:
        ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("Extra tests given to the verifier (mean per task)")
        ax.grid(alpha=0.3, lw=0.4); ax.set_xlim(-0.3, 600)
    axes[0].set_ylabel("False accepts (%)"); axes[0].set_title("Stronger verifier, fewer false accepts"); axes[0].legend(frameon=False)
    axes[1].set_ylabel("Success on held-out tests (%)"); axes[1].set_title("Accuracy vs. always using Haiku 4.5")
    h, l = axes[1].get_legend_handles_labels()
    order = [2, 3, 0, 1] if len(h) == 4 else range(len(h))
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=6)
    fig.savefig(OUT / "test_strength.pdf"); fig.savefig(OUT / "test_strength.png"); plt.close(fig)


if __name__ == "__main__":
    fig_cost_accuracy(); fig_cross_vs_self(); fig_false_accepts(); fig_test_strength()
    print("figures →", sorted(p.name for p in OUT.iterdir()))
