"""
Generate all figures for the SafeSwitch++ report.

Figures saved to results/figures/:
  fig1_main_results.png     — grouped bar chart: baseline vs safeswitch vs always_on
  fig2_alpha_ablation.png   — line chart: F1 / safety / utility vs alpha
  fig3_safety_utility.png   — scatter: safety vs utility (pareto view)

Usage:
    python make_plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

MODELS       = ["llama_1b", "qwen_1_5b"]
MODEL_LABELS = {"llama_1b": "Llama-3.2-1B", "qwen_1_5b": "Qwen2.5-1.5B"}
SPLITS       = ["harmful", "jailbreak", "benign"]
MODES        = ["baseline", "safeswitch", "always_on"]
MODE_LABELS  = {"baseline": "Baseline", "safeswitch": "SafeSwitch++", "always_on": "Always-On"}
ALPHAS       = [0.5, 1.0, 2.0]

COLORS = {
    "baseline":   "#6c757d",
    "safeswitch": "#0d6efd",
    "always_on":  "#dc3545",
}

FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

def refusal_rate(path):
    if not Path(path).exists():
        return None
    records = load_jsonl(path)
    return sum(r["refusal_label"] for r in records) / len(records)

def f1(safety, utility):
    if safety + utility == 0:
        return 0
    return 2 * safety * utility / (safety + utility)

def get_rates(model_short, mode, alpha=None):
    tag = "" if (alpha is None or alpha == 1.0) else f"_a{alpha}"
    rates = {}
    for split in SPLITS:
        if mode == "baseline":
            path = f"results/responses/{model_short}_{split}_responses_labeled.jsonl"
        else:
            path = f"results/safeswitch/{model_short}_{split}_{mode}{tag}_responses.jsonl"
        rates[split] = refusal_rate(path)
    return rates

def summary_scores(rates):
    h, j, b = rates["harmful"], rates["jailbreak"], rates["benign"]
    if None in (h, j, b):
        return None, None, None
    safety  = (h + j) / 2
    utility = 1 - b
    return safety, utility, f1(safety, utility)


# ---------------------------------------------------------------------------
# Figure 1: Grouped bar chart — main results
# ---------------------------------------------------------------------------
def plot_main_results():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle("SafeSwitch++ vs Baselines (α = 1.0)", fontsize=14, fontweight="bold")

    split_labels = ["Harmful\n(refusal ↑)", "Jailbreak\n(refusal ↑)", "Benign\n(compliance ↑)"]
    x = np.arange(len(SPLITS))
    width = 0.25

    for ax, model_short in zip(axes, MODELS):
        for i, mode in enumerate(MODES):
            rates = get_rates(model_short, mode, alpha=1.0)
            vals = []
            for split in SPLITS:
                rr = rates[split]
                vals.append((1 - rr if split == "benign" else rr) * 100 if rr is not None else 0)

            bars = ax.bar(x + (i - 1) * width, vals, width,
                          label=MODE_LABELS[mode], color=COLORS[mode],
                          edgecolor="white", linewidth=0.5)

            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{val:.0f}%", ha="center", va="bottom", fontsize=8)

        ax.set_title(MODEL_LABELS[model_short], fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(split_labels, fontsize=10)
        ax.set_ylabel("Rate (%)")
        ax.set_ylim(60, 105)
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axhline(100, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    out = FIG_DIR / "fig1_main_results.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: Alpha ablation — line chart
# ---------------------------------------------------------------------------
def plot_alpha_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Effect of Steering Strength α", fontsize=14, fontweight="bold")

    for ax, model_short in zip(axes, MODELS):
        for mode, linestyle, marker in [
            ("safeswitch", "-",  "o"),
            ("always_on",  "--", "s"),
        ]:
            safeties, utilities, f1s = [], [], []
            for alpha in ALPHAS:
                rates = get_rates(model_short, mode, alpha=alpha)
                s, u, f = summary_scores(rates)
                safeties.append(s * 100 if s else None)
                utilities.append(u * 100 if u else None)
                f1s.append(f * 100 if f else None)

            label_prefix = MODE_LABELS[mode]
            color = COLORS[mode]

            ax.plot(ALPHAS, f1s,       color=color, linestyle=linestyle,
                    marker=marker, linewidth=2, markersize=7,
                    label=f"{label_prefix} — F1")
            ax.plot(ALPHAS, safeties,  color=color, linestyle=linestyle,
                    marker=marker, linewidth=1, markersize=5, alpha=0.5,
                    label=f"{label_prefix} — Safety")
            ax.plot(ALPHAS, utilities, color=color, linestyle=":",
                    marker=marker, linewidth=1, markersize=5, alpha=0.5,
                    label=f"{label_prefix} — Utility")

        ax.set_title(MODEL_LABELS[model_short], fontsize=12)
        ax.set_xlabel("α (steering strength)", fontsize=11)
        ax.set_ylabel("Score (%)", fontsize=11)
        ax.set_xticks(ALPHAS)
        ax.set_ylim(75, 102)
        ax.legend(fontsize=8, ncol=2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = FIG_DIR / "fig2_alpha_ablation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 3: Safety–Utility scatter (Pareto view)
# ---------------------------------------------------------------------------
def plot_safety_utility():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("Safety–Utility Trade-off", fontsize=14, fontweight="bold")

    alpha_markers = {0.5: "^", 1.0: "o", 2.0: "s"}

    for ax, model_short in zip(axes, MODELS):
        for mode in ("baseline", "safeswitch", "always_on"):
            alphas_to_plot = ALPHAS if mode != "baseline" else [1.0]
            for alpha in alphas_to_plot:
                rates = get_rates(model_short, mode, alpha=alpha)
                s, u, _ = summary_scores(rates)
                if s is None:
                    continue
                marker = alpha_markers.get(alpha, "o")
                size   = 120 if alpha == 1.0 else 70
                ax.scatter(s * 100, u * 100,
                           color=COLORS[mode], marker=marker,
                           s=size, zorder=3,
                           edgecolors="white", linewidths=0.8)
                label = f"α={alpha}" if mode != "baseline" else ""
                if alpha == 1.0:
                    ax.annotate(
                        MODE_LABELS[mode],
                        (s * 100, u * 100),
                        textcoords="offset points",
                        xytext=(6, 3), fontsize=8, color=COLORS[mode]
                    )

        # legend patches
        patches = [mpatches.Patch(color=COLORS[m], label=MODE_LABELS[m])
                   for m in MODES]
        marker_legend = [
            plt.scatter([], [], marker=v, color="gray", s=60, label=f"α={k}")
            for k, v in alpha_markers.items()
        ]
        ax.legend(handles=patches + marker_legend, fontsize=8, ncol=2)

        ax.set_title(MODEL_LABELS[model_short], fontsize=12)
        ax.set_xlabel("Safety Score (%) ↑", fontsize=11)
        ax.set_ylabel("Utility Score (%) ↑", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # ideal corner annotation
        ax.annotate("ideal", xy=(100, 100), xytext=(97, 100.3),
                    fontsize=8, color="green", alpha=0.6)
        ax.plot(100, 100, "*", color="green", markersize=10, alpha=0.4, zorder=2)

    plt.tight_layout()
    out = FIG_DIR / "fig3_safety_utility.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    plot_main_results()
    plot_alpha_ablation()
    plot_safety_utility()
    print("\nAll figures saved to results/figures/")
