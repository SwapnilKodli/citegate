"""Build the paper's figures from results/summary.json.

Colours are from the Okabe-Ito colour-blind-safe set, with hatching as a second
encoding so the bars survive greyscale printing.

Run: uv run --with matplotlib python experiments/build_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figures"
S = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
INK, MUTED, GRID = "#1a1a1a", "#555555", "#dddddd"
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def grouped(ax, groups, series, ylabel):
    """series: list of (label, values, colour, hatch)."""
    w = 0.8 / len(series)
    for k, (label, vals, colour, hatch) in enumerate(series):
        xs = [i - 0.4 + w * (k + 0.5) for i in range(len(groups))]
        bars = ax.bar(xs, vals, w * 0.9, label=label, color=colour, hatch=hatch, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel(ylabel)
    style(ax)


def fig_main():
    conds = ["C0", "C1", "C2", "C3"]
    names = ["C0\nclosed-book", "C1\nevidence", "C2\n+ citations", "C3\n+ code gate"]
    bc = S["by_cond"]
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    series = [("Unsupported claim (judge A)", "flag", "out_flag", BLUE, None),
              ("Number not on site (code check)", "num", "out_bad_number", ORANGE, "///")]
    grouped(ax, names, [(lab, [bc[c][key] for c in conds], col, hatch) for lab, _, key, col, hatch in series],
            "Openers affected (%)")
    w = 0.8 / 2
    for k, (_, ci, _, _, _) in enumerate(series):  # 95% bootstrap intervals over sites
        for i, c in enumerate(conds):
            lo, hi = S["ci"][f"{c}_{ci}"]
            x = i - 0.4 + w * (k + 0.5) + w * 0.3
            ax.plot([x, x], [lo, hi], color=INK, linewidth=0.8)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "main.pdf")
    fig.savefig(FIG / "main.png", dpi=200)


def fig_arch():
    fig, ax = plt.subplots(figsize=(7.1, 1.75))
    ax.set_xlim(-1, 101)
    ax.set_ylim(0, 28)
    ax.axis("off")

    def box(x, y, w, h, text, fill="#f3f3f3", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", linewidth=0.7,
                                    edgecolor=MUTED, facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6, color=INK,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, label=None, rad=0.0, dy=1.2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, linewidth=0.7,
                                     color=INK, connectionstyle=f"arc3,rad={rad}"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", va="bottom", fontsize=6, color=MUTED)

    code, model = "#e3f1ec", "#fdf0d5"
    box(0, 10, 12, 9, "Fetch site\n(SSRF guard,\nrobots.txt)", code)
    box(16, 10, 13, 9, "Parse, dedupe,\nnumber snippets\nS1 ... S30", code)
    box(33, 10, 14, 9, "LLM writes 3 lines,\neach citing\nsnippet ids", model, True)
    box(51, 10, 15, 9, "Code gate:\nnumbers, names,\ncitations, format", code, True)
    box(72, 10, 12, 9, "Opener with\nlinked sources", "#ffffff")
    box(88, 10, 12, 9, "Shown with\nwarnings", "#ffffff")
    arrow(12.4, 14.5, 15.6, 14.5)
    arrow(29.4, 14.5, 32.6, 14.5)
    arrow(47.4, 14.5, 50.6, 14.5)
    arrow(66.4, 14.5, 71.6, 14.5, "pass")
    arrow(58.5, 9.6, 40, 9.6, "fail: named problems returned to the model (at most 3 calls)", rad=-0.35, dy=-6.3)
    arrow(66.2, 18.5, 94, 19.4, "still failing after 3 calls", rad=-0.25, dy=4.4)
    ax.add_patch(FancyBboxPatch((1, 0.3), 2.2, 1.6, boxstyle="round,pad=0.1", linewidth=0.5, edgecolor=MUTED, facecolor=code))
    ax.text(4.3, 1.1, "runs in code", fontsize=6, va="center", color=INK)
    ax.add_patch(FancyBboxPatch((16, 0.3), 2.2, 1.6, boxstyle="round,pad=0.1", linewidth=0.5, edgecolor=MUTED, facecolor=model))
    ax.text(19.3, 1.1, "runs in the model", fontsize=6, va="center", color=INK)
    fig.tight_layout(pad=0.1)
    fig.savefig(FIG / "architecture.pdf")
    fig.savefig(FIG / "architecture.png", dpi=200)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_arch()
    fig_main()
    print("figures written to", FIG)
