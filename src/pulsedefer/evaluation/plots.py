"""Draw the risk-coverage and noise charts from the saved reports."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).parents[3]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894")
plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    }
)


def risk_coverage() -> None:
    curves = json.loads((REPO / "reports" / "deferral.json").read_text())["curves"]
    names = {
        "softmax": "Confidence cut-off",
        "softmax_fast": "Confidence + 120 bpm rule (used)",
        "lac_fast": "Conformal (LAC) + 120 bpm rule",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for col, (split, title) in enumerate(
        (("calib", "Calibration, 30 patients"), ("val", "Validation, 9 patients"))
    ):
        for row, c in enumerate("SV"):
            ax = axes[row, col]
            for (policy, label), color in zip(names.items(), SERIES, strict=True):
                points = curves[policy][split]
                if policy == "lac_fast":  # larger alphas only add empty, deferred sets
                    lowest = np.argmin([p["deferred"] for p in curves[policy]["calib"]])
                    points = points[: lowest + 1]
                x = [100 * p["deferred"] for p in points]
                y = [100 * p[f"silent_{c}"] for p in points]
                # The two confidence curves coincide on calibration; the wide line shows both.
                wide = policy == "softmax"
                ax.plot(
                    x, y, color=color, label=label, lw=5 if wide else 2, alpha=0.45 if wide else 1
                )
            ax.set_title(f"{title}: {c} beats")
            ax.set_xlim(0, 45)
            ax.set_ylim(bottom=0)
            ax.set_ylabel(f"{c} beats silently wrong (%)")
            if row:
                ax.set_xlabel("Beats deferred to a human (%)")
    fig.suptitle("Silent errors against deferral", x=0.01, ha="left", fontsize=14, weight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0, 0.955),
        ncols=3,
        frameon=False,
    )
    fig.text(
        0.01,
        0.01,
        "Vertical scales differ between panels. Beats the detector missed count as silent errors.",
        color=MUTED,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(REPO / "reports" / "risk_coverage.png", dpi=150)


def noise() -> None:
    results = json.loads((REPO / "reports" / "noise_stress.json").read_text())["results"]
    kinds = {"em": "Electrode motion", "ma": "Muscle", "bw": "Baseline wander"}
    panels = {
        "deferred": "Deferred to a human",
        "silent_error_without_gate": "Silent errors without the gate",
        "silent_error": "Silent errors with the gate (used)",
    }
    snrs = (24, 18, 12, 6, 0, -6)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=True)
    for ax, (key, title) in zip(axes, panels.items(), strict=True):
        for (kind, label), color in zip(kinds.items(), SERIES, strict=True):
            y = [100 * results[f"{kind}@{s}"][key] for s in snrs]
            ax.plot(range(6), y, color=color, marker="o", ms=6, mec="white", mew=1.5, label=label)
            if key == "silent_error_without_gate" or kind != "ma":  # elsewhere labels overlap
                ax.annotate(
                    f"{y[-1]:.1f}%",
                    (5, y[-1]),
                    (7, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                )
        clean = 100 * results["clean"][key]
        ax.axhline(clean, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.set_title(f"{title}\n", pad=2)
        ax.text(
            0,
            1.02,
            f"No added noise (dashed): {clean:.2f}%",
            transform=ax.transAxes,
            color=MUTED,
            fontsize=9,
        )
        ax.set_xticks(range(6), [str(s) for s in snrs])
        ax.set_xlim(-0.2, 5.7)
        ax.set_xlabel("Signal-to-noise ratio (dB), noisier to the right")
        ax.set_ylabel("Beats (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(0, 40)
    axes[2].set_ylim(0, 40)
    fig.suptitle(
        "The signal-quality gate turns most hidden errors in heavy noise into visible ones",
        x=0.01,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0, 0.93),
        ncols=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(REPO / "reports" / "noise_stress.png", dpi=150)


if __name__ == "__main__":
    risk_coverage()
    noise()
