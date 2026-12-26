r"""Paper figure.  Static matplotlib PDF.

Form choices (dataviz method):
  fig_tmccs   change-over-x with one magnitude axis -> line chart, log y;
              3 series, categorical identity, legend below.
  fig_sweep   3 panels sharing the x axis (budget), log-log lines, 4 series.
  fig_misalign  two measures of different scale -> NO dual axis; two columns
              of small multiples sharing the x axis (displaced fraction L).
Palette: validated categorical order blue/orange/aqua/violet
(#2a78d6 #eb6834 #1baf7a #4a3aa7, light mode, pass on all six checks).
Text in ink colors; recessive grid; 2px-equivalent lines; no top/right spines.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.7,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "figure.dpi": 200,
})

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def style(ax, logy=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    if logy:
        ax.set_yscale("log")


def fig_tmccs():
    """exp3_tmccs_stats + exp3b_aggregators data (p=3): plain, T-MCCS, Fixed20."""
    alphas = [0.0, 0.5, 0.8, 1.0, 1.1, 1.5, 2.0]
    plain = [3.7526e-02, 2.7326e-02, 9.1780e-03, 3.6343e-03, 2.2231e-03, 3.0575e-04, 2.2864e-05]
    tmccs = [3.8432e-02, 2.6849e-02, 7.4358e-03, 2.6293e-03, 1.5210e-03, 1.7559e-04, 1.0555e-05]
    # Fixed20 from the archived tmccs table (p=3 column of tab:tmccs)
    fixed = [4.39e-02, 2.66e-02, 6.91e-03, 2.45e-03, 1.41e-03, 1.56e-04, 9.24e-06]
    fig, ax = plt.subplots(figsize=(3.35, 1.95))
    style(ax)
    ax.plot(alphas, plain, color=C1, lw=1.4, marker="o", ms=3.4, label="plain median (CCS)", zorder=3)
    ax.plot(alphas, tmccs, color=C3, lw=1.4, marker="s", ms=3.2, label="T-MCCS", zorder=3)
    ax.plot(alphas, fixed, color=C2, lw=1.4, marker="^", ms=3.4, ls="--", label=r"Fixed$_{20}$", zorder=2)
    ax.set_xlabel(r"Zipf skewness $\alpha$")
    ax.set_ylabel("mean absolute rel. error")
    ax.set_xticks(alphas)
    ax.legend(frameon=False, loc="lower left", handlelength=1.6, borderaxespad=0.2)
    ax.annotate("uniform-data cost $2.4\\%$", xy=(0.0, tmccs[0]), xytext=(0.15, 1.6e-1),
                fontsize=6.6, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_tmccs.pdf"))
    plt.close(fig)


def fig_sweep():
    """exp9 p-star equal-byte sweep data (three instances x four budgets)."""
    budgets = [16, 64, 256, 1024]
    data = {
        "zipf1.5 $\\times3$": {
            "CCS":     [1.78e-02, 1.78e-03, 2.61e-04, 3.15e-05],
            "T-MCCS":  [7.28e-03, 1.04e-03, 1.11e-04, 1.66e-05],
            "real-3":  [1.01e+00, 1.01e+00, 1.01e+00, 1.01e+00],
            "per-edge":[6.15e-03, 6.80e-04, 1.04e-04, 1.79e-05],
        },
        "uniform $\\times$ zipf1.1 $\\times$ zipf1.5": {
            "CCS":     [2.26e+00, 7.24e-01, 3.41e-01, 2.15e-01],
            "T-MCCS":  [2.21e+00, 4.18e-01, 5.16e-01, 2.41e-01],
            "real-3":  [1.01e+00, 9.62e-01, 9.46e-01, 9.38e-01],
            "per-edge":[1.47e+00, 8.94e-01, 3.66e-01, 1.67e-01],
        },
        "uniform $\\times3$": {
            "CCS":     [5.64e-01, 4.35e-01, 1.07e-01, 1.43e-02],
            "T-MCCS":  [1.15e+00, 3.11e-01, 8.02e-02, 2.50e-02],
            "real-3":  [5.42e-01, 1.30e-01, 3.97e-02, 1.56e-02],
            "per-edge":[3.16e-01, 6.63e-02, 2.16e-02, 7.62e-03],
        },
    }
    styles = {
        "CCS":     dict(color=C1, marker="o", ms=3.2, lw=1.4),
        "T-MCCS":  dict(color=C3, marker="s", ms=3.0, lw=1.4),
        "real-3":  dict(color=C4, marker="D", ms=2.9, lw=1.3),
        "per-edge":dict(color=C2, marker="^", ms=3.2, lw=1.4, ls="--"),
    }
    fig, axes = plt.subplots(3, 1, figsize=(3.35, 4.3), sharex=True)
    for ax, (name, series) in zip(axes, data.items()):
        style(ax)
        for sname, ys in series.items():
            ax.plot(budgets, ys, **styles[sname], zorder=3)
        ax.set_title(name, fontsize=7.4, loc="left", color=INK, pad=2)
        ax.set_ylabel("rel. error")
    axes[-1].set_xlabel("stored KB per column")
    axes[-1].set_xticks(budgets)
    axes[-1].set_xticklabels(["16", "64", "256", "1024"])
    handles = [plt.Line2D([], [], **styles[s]) for s in styles]
    fig.legend(handles, list(styles), frameon=False, ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.1, handlelength=1.7)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(OUT, "fig_sweep.pdf"))
    plt.close(fig)



def fig_misalign():
    """figure 2 from the registered layout-level results (no hand-typed data).

    Reads results/figure2_misalignment.txt (one line per layout).  Top panel:
    per-layout mean error, the marker at the layout mean and a band across the
    R layouts per (alpha, L).  Bottom panel: exact Psi, marker at the mean
    across layouts.  Log scale on both.
    """
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "results", "figure2_misalignment.txt")
    import collections
    pts = collections.defaultdict(lambda: ([], []))
    for line in open(res):
        line = line.strip()
        if not line.startswith("alpha="):
            continue
        d = dict(kv.split("=") for kv in line.split())
        a = d["alpha"]; L = float(d["L"])
        pts[(a, L)][0].append(float(d["mean_err"]))
        pts[(a, L)][1].append(float(d["psi"]))
    rho = [l.split("=")[1].strip() for l in open(res)
           if l.startswith("# spearman_log")][0]
    L = [0.0, 0.25, 0.5, 0.75, 1.0]
    colors = {"0.8": C1, "1.5": C2}
    markers = {"0.8": "o", "1.5": "^"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.35, 3.15), sharex=True)
    for ax, idx, ylab, title in ((ax1, 0, "relative error", "measurement"),
                                 (ax2, 1, r"exact $\Psi$", "theory, eq. (13)")):
        style(ax)
        for a in ("0.8", "1.5"):
            m = np.array([np.mean(pts[(a, l)][idx]) for l in L])
            lo = np.array([np.min(pts[(a, l)][idx]) for l in L])
            hi = np.array([np.max(pts[(a, l)][idx]) for l in L])
            ax.fill_between(L, lo, hi, color=colors[a], alpha=0.18, lw=0)
            ax.plot(L, m, color=colors[a], lw=1.5, marker=markers[a],
                    ms=3.8, zorder=3, clip_on=False,
                    label=r"$\alpha=" + a + "$")
        ax.set_yscale("log")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=8, loc="left", color=INK2, pad=2)
    ax1.legend(frameon=False, loc="lower right", handlelength=1.5,
               borderaxespad=0.1, fontsize=7.5)
    ax2.annotate(f"Spearman rank correlation {rho} (log scale)",
                 xy=(0.98, 0.06), xycoords="axes fraction", fontsize=7.5,
                 color=INK2, ha="right")
    ax2.set_xlabel("displaced fraction $L$")
    ax2.set_xticks(L)
    fig.tight_layout(pad=0.4, h_pad=0.9)
    fig.savefig(os.path.join(OUT, "figure2_misalignment.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_misalign()
    print("figures written to", os.path.abspath(OUT))
