"""Figures for the benchmark results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import STAGES  # noqa: E402

DEFAULT = {"filter": "hp0.5", "epoch_s": 30.0}
STAGE_COLORS = {"W": "#d4a017", "N1": "#7fb3d5", "N2": "#2e86c1", "N3": "#1b2631", "REM": "#c0392b"}


def stage_profiles(metrics: pd.DataFrame, out: Path, pipeline=DEFAULT) -> Path:
    """Median value of each marker per sleep stage (one dot per subject), default pipeline."""
    sel = metrics[(metrics["filter"] == pipeline["filter"]) & (metrics["epoch_s"] == pipeline["epoch_s"])]
    variants = sel.groupby("family")["variant"].first()
    fams = list(variants.index)
    fig, axes = plt.subplots(1, len(fams), figsize=(3.2 * len(fams), 3.4), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        g = sel[(sel["family"] == fam) & (sel["variant"] == variants[fam])]
        for i, s in enumerate(STAGES):
            y = g[f"median_{s}"].dropna().to_numpy()
            x = np.full(len(y), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(y))
            ax.scatter(x, y, s=14, color=STAGE_COLORS[s], alpha=0.7)
            if len(y):
                ax.hlines(np.median(y), i - 0.3, i + 0.3, color="k", lw=2)
        ax.set_xticks(range(len(STAGES)), STAGES)
        ax.set_title(f"{fam}\n({variants[fam]})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Markers by sleep stage  ·  filter={pipeline['filter']}, epoch={pipeline['epoch_s']:.0f}s")
    fig.tight_layout()
    path = out / "stage_profiles.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def multiverse_plot(metrics: pd.DataFrame, out: Path) -> Path:
    """Each dot = one pipeline (median across subjects). Wide spread = fragile marker."""
    per = (metrics.groupby(["family", "variant", "filter", "epoch_s"])[["separability", "rem_index"]]
           .median().reset_index())
    fams = per.groupby("family")["separability"].median().sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.6 * len(fams) + 1.5), sharey=True)
    for ax, col, title, ref in [(axes[0], "separability", "Wake vs N3 separability (AUC)", 0.5),
                                (axes[1], "rem_index", "REM index (0 = like N3, 1 = like wake)", None)]:
        for i, fam in enumerate(fams):
            y = per.loc[per["family"] == fam, col]
            ax.scatter(y, np.full(len(y), i) + np.random.default_rng(1).uniform(-0.15, 0.15, len(y)),
                       s=18, alpha=0.7)
        if ref is not None:
            ax.axvline(ref, color="grey", ls="--", lw=1)
        else:
            ax.axvline(0, color=STAGE_COLORS["N3"], ls="--", lw=1)
            ax.axvline(1, color=STAGE_COLORS["W"], ls="--", lw=1)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(fams)), fams)
    fig.suptitle("Multiverse: every dot is a different analysis pipeline")
    fig.tight_layout()
    path = out / "multiverse.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
