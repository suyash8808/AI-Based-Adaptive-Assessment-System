"""
plot_results.py — Reproduces Figure 1 (Phase Profile, Speedup, Efficiency)
from HPC_PBL_ProgressReport_3_Final.pdf.

Reads 'benchmark_results.csv' if present to overlay measured multi-core speedup,
or falls back to the Report Table 3 & Table 4 values (s = 0.050).
"""

import csv
import os
import matplotlib.pyplot as plt
import numpy as np


def load_csv(path):
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return rows if rows else None


def main():
    csv_data = load_csv("benchmark_results.csv")

    # Default single-thread profile from Report Table 3 (ms)
    if csv_data:
        t1 = csv_data[0]
        phase_ms = [
            t1["ingest_s"] * 1000.0,
            t1["estimate_s"] * 1000.0,
            max(t1["reduce_s"] * 1000.0, 0.05),
            max(t1["prefix_s"] * 1000.0, 0.05),
        ]
        s = (t1["ingest_s"] + t1["prefix_s"]) / t1["total_s"]
    else:
        phase_ms = [41.2, 788.2, 0.2, 0.3]
        s = 0.050

    n_vals = np.array([1, 2, 4, 8, 16, 32, 64], dtype=float)
    amdahl = 1.0 / (s + (1.0 - s) / n_vals)
    gustafson = n_vals - s * (n_vals - 1.0)
    strong_eff = (amdahl / n_vals) * 100.0
    weak_eff = (gustafson / n_vals) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # (a) Measured single-thread phase profile (log scale)
    labels = ["Ingestion\n(serial)", "Estimation +\nselection\n(parallel)", "Reduction\n(parallel)", "Prefix sum\n(serial)"]
    colors = ["#b3403a", "#2f5f8a", "#2f5f8a", "#b3403a"]
    bars = axes[0].bar(labels, phase_ms, color=colors, edgecolor="#333333", linewidth=0.7)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Time (ms, log scale)")
    axes[0].set_title("(a) Measured Profile (T = 1)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, phase_ms):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val:.1f}",
                     ha="center", va="bottom", fontsize=9)

    # (b) Speedup: Ideal vs Amdahl vs Gustafson (+ Measured if available)
    axes[1].plot(n_vals, n_vals, "k--", label="Ideal")
    axes[1].plot(n_vals, amdahl, "o-", color="#2f5f8a", label=f"Amdahl (s={s:.3f})")
    axes[1].plot(n_vals, gustafson, "s-", color="#2e7d32", label="Gustafson (scaled)")
    axes[1].axhline(1.0 / s, color="#b3403a", linestyle=":", linewidth=1.2, label=f"Limit {1.0/s:.1f}x")
    if csv_data:
        meas_n = [r["threads"] for r in csv_data]
        meas_sp = [r["speedup"] for r in csv_data]
        axes[1].plot(meas_n, meas_sp, "D-", color="#d97706", linewidth=2, label="Measured (OpenMP)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(n_vals)
    axes[1].set_xticklabels([str(int(x)) for x in n_vals])
    axes[1].set_xlabel("Threads / nodes (n)")
    axes[1].set_ylabel("Speedup")
    axes[1].set_title("(b) Speedup")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    # (c) Efficiency: Strong vs Weak Scaling (+ Measured if available)
    axes[2].plot(n_vals, strong_eff, "o-", color="#2f5f8a", label="Strong scaling (Amdahl)")
    axes[2].plot(n_vals, weak_eff, "s-", color="#2e7d32", label="Weak scaling (Gustafson)")
    if csv_data:
        meas_n = [r["threads"] for r in csv_data]
        meas_eff = [r["efficiency_pct"] for r in csv_data]
        axes[2].plot(meas_n, meas_eff, "D-", color="#d97706", linewidth=2, label="Measured (OpenMP)")
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks(n_vals)
    axes[2].set_xticklabels([str(int(x)) for x in n_vals])
    axes[2].set_ylim(0, 108)
    axes[2].set_xlabel("Threads / nodes (n)")
    axes[2].set_ylabel("Efficiency (%)")
    axes[2].set_title("(c) Efficiency")
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    out_file = "performance_plots.png"
    plt.savefig(out_file, dpi=180)
    print(f"Saved performance chart to {out_file}")


if __name__ == "__main__":
    main()
