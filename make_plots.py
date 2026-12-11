"""Figures for the report and slides, drawn from the CSV files in results/.

Usage:
    python make_plots.py              # writes results/fig_*.png

Needs results/results.csv and results/scalability.csv (from run_experiments.py
and run_scalability.py). The CELF trace figure is drawn only if
results/celf_trace.csv exists (from run_celf_trace.py).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                        # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

RESULTS = Path("results")
LEVELS = ["low", "medium", "high"]
SUPER = "superspreader (CELF on spread)"     # method name used in results.csv

# One fixed color per method, the same in every figure. In this order the
# palette is colorblind-safe (checked with a Delta E validator).
COLOR = {"greedy": "#2a78d6", "CELF": "#eb6834", "weighted degree": "#1baf7a",
         "degree": "#eda100", "betweenness": "#e87ba4", SUPER: "#008300",
         "random": "#898781", "brute force": "#0b0b0b"}
MARKER = {"greedy": "o", "CELF": "s", "weighted degree": "^", "degree": "v",
          "betweenness": "D", SUPER: "p", "random": "", "brute force": "*"}
ROLE_COLOR = {"NUR": "#2a78d6", "MED": "#eb6834", "ADM": "#1baf7a", "PAT": "#eda100"}
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK,
    "axes.titlelocation": "left", "axes.titlesize": 10, "font.size": 9,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
    "lines.markeredgewidth": 1, "lines.markeredgecolor": SURFACE,
})


def read(name):
    with open(RESULTS / name, newline="") as fh:
        return list(csv.DictReader(fh))


def label(method):
    return "superspreader" if method == SUPER else method


def level_title(rows, level):
    rate = float(next(r for r in rows if r["level"] == level)["attack_rate"])
    return f"{level}: {rate:.0%} infected without vaccine"


def save(fig, name):
    fig.savefig(RESULTS / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", RESULTS / name)


# Figure 1: infections prevented vs k, one panel per infection level ---------

def fig_averted(rows):
    order = ["random", "betweenness", "degree", SUPER, "weighted degree",
             "CELF", "greedy", "brute force"]                 # drawn last = on top
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, level in zip(axes, LEVELS):
        for m in order:
            pts = sorted((int(r["k"]), float(r["averted_eval"]))
                         for r in rows if r["level"] == level and r["method"] == m)
            ks, ys = zip(*pts)
            if m == "brute force":
                ax.plot(ks, ys, "*", color=COLOR[m], markersize=11, label="brute force (optimal)")
            else:
                ax.plot(ks, ys, marker=MARKER[m], color=COLOR[m], label=label(m),
                        linestyle="--" if m == "random" else "-")
        ax.axhline(0, color="#c3c2b7", linewidth=0.8)
        ax.set_title(level_title(rows, level))
        ax.set_xlabel("number of vaccines k")
        ax.set_xticks(range(1, 11))
    axes[0].set_ylabel("expected infections prevented, f(S)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    save(fig, "fig_averted.png")


# Figure 2: cost of greedy vs CELF at the largest k ---------------------------

def fig_cost(rows, srows):
    kmax = max(int(r["k"]) for r in rows)
    cases = [(f"ward\n{lv}", [r for r in rows if r["level"] == lv and int(r["k"]) == kmax])
             for lv in LEVELS]
    cases += [(f"email\n{obj}", [r for r in srows if r["objective"] == obj and int(r["k"]) == kmax])
              for obj in ("vaccination", "superspreader")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, column in zip(axes, ("evaluations", "seconds")):
        for i, (case, part) in enumerate(cases):
            g = float(next(r[column] for r in part if r["method"] == "greedy"))
            c = float(next(r[column] for r in part if r["method"] == "CELF"))
            ax.bar(i - 0.2, g, 0.36, color=COLOR["greedy"], label="greedy" if i == 0 else None)
            ax.bar(i + 0.2, c, 0.36, color=COLOR["CELF"], label="CELF" if i == 0 else None)
            ax.text(i + 0.2, c, f"{g / c:.0f}x", ha="center", va="bottom", fontsize=8)
        ax.set_yscale("log")
        ax.set_xticks(range(len(cases)), [case for case, _ in cases])
        ax.grid(False, axis="x")
        ax.set_title(f"{column} for k = {kmax}  (label: greedy / CELF)")
    axes[0].set_ylabel("evaluations of f(S)")
    axes[1].set_ylabel("seconds")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_cost.png")


# Figure 3: how close each method gets to the optimal set (k <= 3) -----------

def fig_ratio(rows):
    methods = ["greedy", "CELF", "weighted degree", "degree", "betweenness", SUPER, "random"]
    ks = sorted({int(r["k"]) for r in rows if r["method"] == "brute force"})
    cols = [(lv, k) for lv in LEVELS for k in ks]
    ratio = {(r["level"], r["method"], int(r["k"])): float(r["ratio_to_optimum"])
             for r in rows if r["ratio_to_optimum"]}
    matrix = [[ratio[(lv, m, k)] for lv, k in cols] for m in methods]

    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    blues = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#0d366b"])
    ax.imshow(matrix, cmap=blues, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.55 else INK)
    for j in range(len(ks), len(cols), len(ks)):             # gap between levels
        ax.axvline(j - 0.5, color=SURFACE, linewidth=3)
    for i, lv in enumerate(LEVELS):
        ax.text(i * len(ks) + (len(ks) - 1) / 2, -0.75, lv, ha="center", va="bottom")
    ax.set_xticks(range(len(cols)), [f"k={k}" for _, k in cols])
    ax.set_yticks(range(len(methods)), [label(m) for m in methods])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("f(S) / f(optimal S) on the selection worlds (brute force, k <= 3)", pad=24)
    save(fig, "fig_ratio.png")


# Figure 4: roles of the people chosen at the largest k -----------------------

def fig_roles(rows):
    kmax = max(int(r["k"]) for r in rows)
    methods = ["greedy", "CELF", SUPER, "weighted degree", "degree", "betweenness"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, level in zip(axes, LEVELS):
        for y, m in enumerate(methods):
            r = next(r for r in rows
                     if r["level"] == level and r["method"] == m and int(r["k"]) == kmax)
            counts = dict(part.split(":") for part in r["roles"].split())
            left = 0
            for role, color in ROLE_COLOR.items():
                c = int(counts.get(role, 0))
                if c == 0:
                    continue
                ax.barh(y, c, left=left, height=0.6, color=color, edgecolor=SURFACE, linewidth=1.5)
                ax.text(left + c / 2, y, str(c), ha="center", va="center", fontsize=8,
                        color=INK if role == "PAT" else "white")
                left += c
        ax.set_yticks(range(len(methods)), [label(m) for m in methods])
        ax.invert_yaxis()
        ax.set_xlim(0, kmax)
        ax.set_xlabel(f"people among the {kmax} chosen")
        ax.set_title(level_title(rows, level))
        ax.grid(False, axis="y")
    fig.legend(handles=[Patch(color=c, label=r) for r, c in ROLE_COLOR.items()],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16),
               title="role  (whole ward: 27 NUR, 11 MED, 8 ADM, 29 PAT)")
    fig.tight_layout()
    save(fig, "fig_roles.png")


# Figure 5: why CELF differs from greedy (stored gain vs. true gain) ----------

def fig_trace(trows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, level in zip(axes, LEVELS):
        part = sorted((r for r in trows if r["level"] == level), key=lambda r: int(r["round"]))
        rounds = [int(r["round"]) for r in part]
        best = [float(r["best_gain"]) for r in part]
        stale = [float(r["best_stale"]) for r in part]
        celf = [float(r["celf_gain"]) for r in part]
        missed = [int(r["round"]) for r in part if r["celf_pick"] != r["best_pick"]]
        for rnd in missed:
            ax.axvspan(rnd - 0.5, rnd + 0.5, color="#f0efec", zorder=0)
        ax.vlines(rounds, stale, best, color=COLOR["greedy"], linewidth=1, alpha=0.6)
        ax.plot(rounds, stale, "o", color=COLOR["greedy"], markerfacecolor=SURFACE,
                markeredgecolor=COLOR["greedy"], label="gain CELF had stored for that person (stale)")
        ax.plot(rounds, best, "o-", color=COLOR["greedy"], label="best available person, true gain")
        ax.plot(rounds, celf, "s-", color=COLOR["CELF"], label="person CELF picked, its gain")
        ax.set_title(f"{level}: CELF missed the best in {len(missed)} of {len(part)} rounds", fontsize=9)
        ax.set_xticks(rounds)
        ax.set_xlabel("round (which vaccine)")
    axes[0].set_ylabel("marginal gain of the next vaccine")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    save(fig, "fig_celf_trace.png")


def main():
    rows, srows = read("results.csv"), read("scalability.csv")
    fig_averted(rows)
    fig_cost(rows, srows)
    fig_ratio(rows)
    fig_roles(rows)
    if (RESULTS / "celf_trace.csv").exists():
        fig_trace(read("celf_trace.csv"))
    else:
        print("no results/celf_trace.csv: run run_celf_trace.py first for the CELF trace figure")


if __name__ == "__main__":
    main()
