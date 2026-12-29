"""Draw the Vietnamese report/slide figures from the saved CSV files. No experiment is run again.

    python experiments/draw_report_figures.py

Output: results/report_figs_vi/*.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "report_figs_vi"

BLUES = {1: "#90cdf4", 2: "#4299e1", 3: "#2b6cb0"}
BLUE, ORANGE, GREEN, GRAY = "#2b6cb0", "#dd6b20", "#2f855a", "#718096"
MARK = dict(markersize=5.5, linewidth=1.8, markeredgecolor="white", markeredgewidth=0.7)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8})


def read(*parts):
    with open(RESULTS.joinpath(*parts), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def vi(v, _=None):
    """One decimal, with a decimal comma."""
    return f"{v:.1f}".replace(".", ",")


def clean(ax, step=None):
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    if step:
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(FuncFormatter(vi))


def error_bars(ax, x, mean, sd, color, **kw):
    mean, sd = np.array(mean), np.array(sd)
    ax.errorbar(x, mean, yerr=[np.minimum(sd, mean), sd], fmt="none", ecolor=color, **kw)


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, facecolor="white")
    plt.close(fig)
    print(OUT / name)


def depth():
    rows = {(int(r["N"]), int(r["p"])): r for r in read("scenario2_depth", "summary.csv")}
    ps = [1, 2, 3]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for k, (n, color, marker) in enumerate([(10, BLUE, "o"), (12, ORANGE, "s")]):
        get = lambda key: [float(rows[n, p][key]) for p in ps]
        x = np.array(ps) + (k - 0.5) * 0.07
        error_bars(a, x, get("gap_mean"), get("gap_std"), color, alpha=0.5, elinewidth=1.1)
        a.plot(x, get("gap_mean"), color=color, marker=marker, label=f"N = {n}", **MARK)
        b.plot(ps, 100 * np.array(get("p_opt_mean")), color=color, marker=marker, **MARK)
    a.set_title("Gap G theo độ sâu", fontsize=10, fontweight="bold")
    b.set_title("$P_{opt}$ theo độ sâu", fontsize=10, fontweight="bold")
    clean(a, 0.1)
    clean(b)
    a.set_ylim(0, 0.55)
    b.set_ylim(0, 3.8)
    b.yaxis.set_major_locator(MultipleLocator(1))
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    for ax in (a, b):
        ax.set_xlim(0.8, 3.2)
        ax.set_xticks(ps)
        ax.set_xlabel("Độ sâu p")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.52, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.5)
    save(fig, "KB2_do_sau.png")


def size():
    rows = {(int(r["N"]), r["method"]): r for r in read("scenario3_size", "summary.csv")}
    ns = [6, 8, 10, 12]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.0))
    handles = []
    for p, marker in ((1, "o"), (2, "s"), (3, "D")):
        cell = [rows[n, f"QAOA p={p}"] for n in ns]
        handles += a.plot(ns, [float(r["gap_mean"]) for r in cell], color=BLUES[p], marker=marker,
                          label=f"QAOA p = {p}", **MARK)
        b.plot(ns, [100 * float(r["p_opt_mean"]) for r in cell], color=BLUES[p], marker=marker, **MARK)
    for method, color, marker in (("Greedy", ORANGE, "^"), ("SA", GREEN, "v")):
        handles += a.plot(ns, [float(rows[n, method]["gap_mean"]) for n in ns], color=color, marker=marker,
                          label=method, clip_on=False, **MARK)
    handles += b.plot(ns, [200 / 2 ** n for n in ns], color=GRAY, marker="X", linestyle="--",
                      label="Đoán ngẫu nhiên", **MARK)
    a.set_title("Gap G theo số AP", fontsize=10, fontweight="bold")
    b.set_title("$P_{opt}$ theo số AP (thang log)", fontsize=10, fontweight="bold")
    clean(a, 0.1)
    clean(b)
    a.set_ylim(0, 0.42)
    b.set_yscale("log")
    b.set_ylim(0.03, 35)
    b.yaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    b.yaxis.set_minor_locator(NullLocator())
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%".replace(".", ",")))
    for ax in (a, b):
        ax.set_xlim(5.6, 12.4)
        ax.set_xticks(ns)
        ax.set_xlabel("Số AP (N)")
    handles = [handles[i] for i in (0, 3, 1, 4, 2, 5)]
    fig.legend(handles, [h.get_label() for h in handles], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.52, 1.01), columnspacing=2)
    fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=2)
    save(fig, "KB3_so_AP.png")


def noise():
    rows = {(int(r["N"]), int(r["p"])): r for r in read("scenario4_noise", "summary.csv")}
    styles = [("noiseless", "#257de0", "o", "Không nhiễu"), ("kingston", "#f2a600", "s", "Nhiễu kiểu Kingston"),
              ("literature", "#d1481a", "^", "Nhiễu theo tài liệu (0,1% / 1%)")]
    ps = [1, 2, 3]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.7), sharex="col")
    for j, n in enumerate((8, 10)):
        for i, (key, scale) in enumerate((("gap", 1), ("p_opt", 100))):
            ax = axes[i, j]
            for k, (name, color, marker, label) in enumerate(styles):
                mean = [scale * float(rows[n, p][f"{key}_{name}_mean"]) for p in ps]
                sd = [scale * float(rows[n, p][f"{key}_{name}_std"]) for p in ps]
                x = np.array(ps) + (k - 1) * 0.07
                error_bars(ax, x, mean, sd, color, alpha=0.45, elinewidth=0.9)
                ax.plot(x, mean, color=color, marker=marker, label=label, **MARK)
            clean(ax, 0.2 if key == "gap" else None)
            ax.tick_params(labelsize=8)
            ax.set_xlim(0.75, 3.25)
            ax.set_xticks(ps, [f"p = {p}\n{p * n * (n - 1) // 2} cổng RZZ" for p in ps])
            if key == "gap":
                ax.set_ylim(0, 0.65)
                ax.set_title(f"N = {n}", fontsize=9.5, fontweight="bold", pad=5)
            else:
                ax.set_ylim(0, 16 if n == 8 else 6.4)
                ax.yaxis.set_major_locator(MultipleLocator(5 if n == 8 else 2))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    axes[0, 0].set_ylabel("Gap G")
    axes[1, 0].set_ylabel("$P_{opt}$")
    fig.align_ylabels(axes[:, 0])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.53, 1.0), columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.9, w_pad=1.5)
    save(fig, "KB4_nhieu_cong.png")


def optimizers():
    curves = read("scenario5_optimizers", "convergence.csv")
    rows = {(r["shots"], r["optimizer"]): r for r in read("scenario5_optimizers", "summary.csv")}
    calls = [int(r["call"]) for r in curves]
    shots = ["100", "1024", "4000", "exact"]
    dashed = (0, (3, 1.5))
    styles = [("COBYLA", BLUE), ("SPSA", ORANGE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
    for k, (name, color) in enumerate(styles):
        for s, line in (("0", "-"), ("1024", dashed)):       # 0 = exact expectation
            a.plot(calls, [float(r[f"{name}_{s}"]) for r in curves], color=color, linewidth=1.6, linestyle=line)
        x = np.arange(4) + (k - 0.5) * 0.38
        mean = [float(rows[s, name]["gap_mean"]) for s in shots]
        b.bar(x, mean, width=0.35, color=color, zorder=2)
        error_bars(b, x, mean, [float(rows[s, name]["gap_std"]) for s in shots], "#334155", elinewidth=0.9,
                   capsize=2, zorder=3)
    a.set_title("Đường hội tụ", fontsize=10, fontweight="bold")
    b.set_title("Kết quả cuối", fontsize=10, fontweight="bold")
    a.set_xlim(0, 200)
    a.set_xticks(range(0, 201, 50))
    a.set_xlabel("Số lần đánh giá mạch")
    a.set_ylabel("Gap G")
    b.set_xticks(range(4), ["100", "1024", "4000", "Chính xác"])
    b.set_xlabel("Số shot mỗi lần đánh giá")
    for ax in (a, b):
        clean(ax, 0.2)
        ax.set_ylim(0, 1.15)
    a.legend([Line2D([], [], color="#475569", linewidth=1.6), Line2D([], [], color="#475569", linewidth=1.6,
             linestyle=dashed)], ["Chính xác", "1024 shot"], loc="lower left", frameon=False, fontsize=8.5)
    fig.legend([Patch(color=c) for _, c in styles], [n for n, _ in styles], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.53, 1.01), handlelength=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.6)
    save(fig, "KB5_COBYLA_SPSA.png")


def environment():
    rows = read("scenario6_environment", "summary.csv")
    names = {"Commercial": "Thương mại", "Residential": "Nhà ở", "Office": "Văn phòng"}
    styles = [("Greedy", "Greedy", ORANGE), ("SA", "SA", GREEN)] + [(f"QAOA p={p}", f"QAOA p = {p}", BLUES[p])
                                                                    for p in (1, 2, 3)]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for ax, shadow, title in zip(axes, (False, True), ("Không shadowing", "Có shadowing")):
        cell = {(r["environment"], r["method"]): float(r["gap_mean"]) for r in rows
                if (float(r["sigma_db"]) > 0) == shadow}
        for k, (method, label, color) in enumerate(styles):
            ax.bar(np.arange(3) + (k - 2) * 0.165, [cell[e, method] for e in names], width=0.15, color=color,
                   zorder=2, label=label)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(range(3), names.values())
        clean(ax, 0.1)
        ax.set_ylim(0, 0.42)
    axes[0].set_ylabel("Gap G")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.53, 1.01), handlelength=1.3, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.8)
    save(fig, "KB6_moi_truong.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (depth, size, noise, optimizers, environment):
        draw()
