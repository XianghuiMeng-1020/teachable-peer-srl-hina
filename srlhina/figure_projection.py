"""Condition-level HINA projection figure (Multi-Agent vs Single-Agent).

Reads the cleaned, session-normalised fractional profile written by
``srlhina.network.primary_test`` and renders a descriptive projection.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from srlhina.paths import FIGURES, RESULTS

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8,
        "figure.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
    }
)

BLACK = "#222222"

# Export baseline
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,  # TrueType font embedding
        "svg.fonttype": "none",  # editable text in SVG
        "savefig.bbox": "tight",  # trim whitespace
        "savefig.dpi": 300,
    }
)


def save_cns_figure(fig, filename):
    """Export a vector PDF and a 300 dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)


SOURCE = RESULTS / "primary_cleaned_session_full_fractional_normalized.csv"
OUT_STEM = FIGURES / "hina_condition_projection"
SOURCE_DATA = FIGURES / "hina_condition_projection_source.csv"

PROCESSES = ["ORIENT_TASK", "PLAN", "MONITOR", "EVALUATE", "ADAPT", "TASK_WORK"]
PROCESS_LABELS = {
    "ORIENT_TASK": "Orient task",
    "PLAN": "Plan",
    "MONITOR": "Monitor",
    "EVALUATE": "Evaluate",
    "ADAPT": "Adapt",
    "TASK_WORK": "Task work",
}
PARTNERS = ["HUMAN_PEER", "AI_ASSISTANT", "AI_PEER"]
PARTNER_LABELS = {
    "HUMAN_PEER": "Human peer",
    "AI_ASSISTANT": "AI assistant",
    "AI_PEER": "AI peer",
}

# Reference-figure palette, assigned semantically to recorded interaction partners.
REFERENCE_ORANGE = "#E6A216"
REFERENCE_BLUE = "#3B73D1"
REFERENCE_MAGENTA = "#D33F78"
REFERENCE_GRAY = "#8C8C8C"
REFERENCE_LIGHT_GRAY = "#D6D9DC"
PARTNER_COLORS = {
    "HUMAN_PEER": REFERENCE_MAGENTA,
    "AI_ASSISTANT": REFERENCE_BLUE,
    "AI_PEER": REFERENCE_ORANGE,
}


def load_frozen_profile():
    """Read the FINAL cleaned, session-normalized fractional profile only."""
    df = pd.read_csv(SOURCE)
    assert len(df) == 30
    assert df["condition"].value_counts().to_dict() == {
        "Multi-Agent": 16,
        "Single-Agent": 14,
    }

    rows = []
    for condition in ["Single-Agent", "Multi-Agent"]:
        subset = df[df["condition"] == condition]
        for process in PROCESSES:
            for partner in PARTNERS:
                col = f"{process}__{partner}"
                structural = not (condition == "Single-Agent" and partner == "AI_PEER")
                rows.append(
                    {
                        "condition": condition,
                        "process": process,
                        "partner": partner,
                        "composite_node": col,
                        "n_sessions": len(subset),
                        "structurally_available": structural,
                        "mean_session_share": float(subset[col].mean()),
                    }
                )

    source = pd.DataFrame(rows)
    # Each condition mean is computed over complete, per-session profiles summing to one.
    sums = source.groupby("condition")["mean_session_share"].sum()
    assert np.allclose(sums.to_numpy(), 1.0)
    assert (
        source.loc[
            (source["condition"] == "Single-Agent") & (source["partner"] == "AI_PEER"),
            "mean_session_share",
        ]
        .eq(0)
        .all()
    )
    source.to_csv(SOURCE_DATA, index=False)
    return source


def edge_width(share, maximum):
    """Shared linear scale across panels; small intercept preserves hairline visibility."""
    return 0.18 + 9.5 * (share / maximum)


def draw_panel(ax, source, condition, panel_label, maximum):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    process_y = dict(zip(PROCESSES, np.linspace(0.82, 0.18, len(PROCESSES))))
    partner_y = {"HUMAN_PEER": 0.72, "AI_ASSISTANT": 0.45, "AI_PEER": 0.18}
    x_process, x_partner = 0.22, 0.78

    ax.text(0.0, 1.01, panel_label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    title = condition
    if condition == "Multi-Agent":
        title += " (+ AI peer)"
    ax.text(0.50, 1.01, title, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="center")
    ax.text(x_process, 0.93, "Learning process", ha="center", va="center", fontsize=7.3, fontweight="bold")
    ax.text(x_partner, 0.93, "Recorded interaction partner", ha="center", va="center", fontsize=7.3, fontweight="bold")

    panel = source[source["condition"] == condition]
    for row in panel.itertuples():
        if not row.structurally_available or row.mean_session_share <= 0:
            continue
        # Gentle curvature separates parallel links while retaining reference-figure simplicity.
        rad = {"HUMAN_PEER": -0.05, "AI_ASSISTANT": 0.0, "AI_PEER": 0.05}[row.partner]
        edge = FancyArrowPatch(
            (x_process + 0.018, process_y[row.process]),
            (x_partner - 0.018, partner_y[row.partner]),
            arrowstyle="-",
            connectionstyle=f"arc3,rad={rad}",
            linewidth=edge_width(row.mean_session_share, maximum),
            color=PARTNER_COLORS[row.partner],
            alpha=0.70,
            capstyle="round",
            joinstyle="round",
            zorder=1,
        )
        ax.add_patch(edge)

    # Process nodes and direct labels.
    for process in PROCESSES:
        y = process_y[process]
        ax.scatter(x_process, y, s=40, facecolor=REFERENCE_GRAY, edgecolor=BLACK, linewidth=0.55, zorder=3)
        ax.text(x_process - 0.028, y, PROCESS_LABELS[process], ha="right", va="center", fontsize=6.8, color=BLACK)

    available_partners = ["HUMAN_PEER", "AI_ASSISTANT"]
    if condition == "Multi-Agent":
        available_partners.append("AI_PEER")
    for partner in available_partners:
        y = partner_y[partner]
        color = PARTNER_COLORS[partner]
        ax.scatter(x_partner, y, s=54, facecolor=color, edgecolor=BLACK, linewidth=0.6, zorder=4)
        ax.text(
            x_partner + 0.028,
            y,
            PARTNER_LABELS[partner],
            ha="left",
            va="center",
            fontsize=7.0,
            color=BLACK,
            fontweight="bold" if partner == "AI_PEER" else "normal",
        )

    if condition == "Multi-Agent":
        ax.text(
            x_partner + 0.028,
            partner_y["AI_PEER"] - 0.045,
            "added in Multi-Agent",
            color=REFERENCE_ORANGE,
            fontsize=5.8,
            ha="left",
            va="top",
        )

    ax.text(
        0.50,
        0.06,
        f"n = {(panel['n_sessions'].iloc[0])} collaborative sessions",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.2,
        color="#555555",
    )


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    source = load_frozen_profile()
    maximum = float(source["mean_session_share"].max())

    # Nature-family double-column width: 183 mm.
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 104 / 25.4))
    draw_panel(axes[0], source, "Single-Agent", "(a)", maximum)
    draw_panel(axes[1], source, "Multi-Agent", "(b)", maximum)

    partner_handles = [
        Line2D(
            [0],
            [0],
            color=PARTNER_COLORS[p],
            lw=3.2,
            marker="o",
            markersize=5,
            markeredgecolor=BLACK,
            markeredgewidth=0.45,
            label=PARTNER_LABELS[p],
        )
        for p in PARTNERS
    ]
    fig.legend(
        handles=partner_handles,
        loc="lower center",
        bbox_to_anchor=(0.31, 0.005),
        ncol=3,
        columnspacing=1.5,
        handlelength=1.8,
        fontsize=6.5,
        frameon=False,
    )

    width_examples = [0.01, 0.10, 0.25, 0.50]
    width_handles = [
        Line2D([0], [0], color=REFERENCE_GRAY, lw=edge_width(v, maximum), label=f"{int(v * 100)}%")
        for v in width_examples
    ]
    fig.legend(
        handles=width_handles,
        title="Mean session share",
        loc="lower center",
        bbox_to_anchor=(0.79, -0.005),
        ncol=4,
        columnspacing=1.0,
        handlelength=2.2,
        fontsize=6.2,
        title_fontsize=6.5,
        frameon=False,
    )

    fig.text(
        0.5,
        -0.025,
        "Widths share one scale across panels. Profiles use fractional 1/k allocation and equal-weight session means; "
        "edges are descriptive, not edge-wise significance tests.",
        ha="center",
        va="top",
        fontsize=5.6,
        color="#555555",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.17, wspace=0.18)
    save_cns_figure(fig, OUT_STEM)
    plt.close(fig)
    print(f"Wrote {OUT_STEM}.pdf")
    print(f"Wrote {OUT_STEM}.png")
    print(f"Wrote {SOURCE_DATA}")


if __name__ == "__main__":
    main()
