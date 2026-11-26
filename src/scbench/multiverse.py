"""Multiverse benchmark: every measure x every reasonable preprocessing choice.

A marker of conscious state is only useful if its verdict survives the
arbitrary choices an analyst makes (filtering, epoch length, parameters).
Here every combination is run and the spread of the results is reported
(Steegen et al., 2016, "multiverse analysis").
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from . import measures as m

# --- data-level choices ------------------------------------------------------
FILTERS = {"none": (None, None), "hp0.5": (0.5, None), "hp1": (1.0, None)}
EPOCH_SECONDS = (30.0, 10.0)


# --- measure-level choices ---------------------------------------------------
@dataclass(frozen=True)
class MeasureSpec:
    family: str          # what the marker is (LZc, PermEn, ...)
    variant: str         # which parameter setting
    func: Callable       # f(data_2d, sfreq, freqs, pxx) -> 1-D array (one value per epoch)


def _per_epoch(fn):
    return lambda data, sf, f, p: np.array([fn(x) for x in data])


MEASURES = [
    MeasureSpec("LZc", "median", _per_epoch(lambda x: m.lempel_ziv(x, "median"))),
    MeasureSpec("LZc", "mean", _per_epoch(lambda x: m.lempel_ziv(x, "mean"))),
    MeasureSpec("PermEn", "order3", _per_epoch(lambda x: m.permutation_entropy(x, 3))),
    MeasureSpec("PermEn", "order4", _per_epoch(lambda x: m.permutation_entropy(x, 4))),
    MeasureSpec("PermEn", "order5", _per_epoch(lambda x: m.permutation_entropy(x, 5))),
    MeasureSpec("SpecExponent", "30-45Hz", lambda d, sf, f, p: m.spectral_exponent_from_psd(f, p, (30, 45))),
    MeasureSpec("SpecExponent", "20-45Hz", lambda d, sf, f, p: m.spectral_exponent_from_psd(f, p, (20, 45))),
    MeasureSpec("SpecEntropy", "0.5-45Hz", lambda d, sf, f, p: m.spectral_entropy_from_psd(f, p, (0.5, 45))),
    MeasureSpec("RelDelta", "baseline", lambda d, sf, f, p: m.relative_band_power_from_psd(f, p)),
]


def compute_features(data: np.ndarray, sfreq: float, specs=MEASURES) -> pd.DataFrame:
    """One row per epoch, one column per measure variant ('family|variant')."""
    freqs, pxx = m.psd(data, sfreq)
    return pd.DataFrame({f"{s.family}|{s.variant}": s.func(data, sfreq, freqs, pxx) for s in specs})


def run_subject(rec, specs=MEASURES) -> pd.DataFrame:
    """All epoch-level features for one subject across the whole multiverse (long format)."""
    from .data import epochs_array

    out = []
    for (fname, (lf, hf)), ep_s in itertools.product(FILTERS.items(), EPOCH_SECONDS):
        data, stages, sfreq = epochs_array(rec, lf, hf, ep_s)
        feats = compute_features(data, sfreq, specs)
        feats["stage"] = stages
        long = feats.melt(id_vars="stage", var_name="measure", value_name="value")
        long[["family", "variant"]] = long["measure"].str.split("|", expand=True)
        long["filter"] = fname
        long["epoch_s"] = ep_s
        long["subject"] = rec.subject
        out.append(long.drop(columns="measure"))
    return pd.concat(out, ignore_index=True)


# --- benchmark metrics ---------------------------------------------------------
def _auc(a, b) -> float:
    """P(value in a > value in b). 0.5 = no separation."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    u = mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(u / (len(a) * len(b)))


def subject_metrics(features: pd.DataFrame) -> pd.DataFrame:
    """Benchmark metrics per subject x pipeline (filter, epoch length, measure).

    - separability: how well the marker separates wake from deep sleep (N3),
      0.5 = chance, 1 = perfect (direction-free AUC).
    - depth_rho: Spearman correlation with sleep depth W<N1<N2<N3 (REM excluded),
      signed so that positive = marker decreases as sleep deepens.
    - rem_index: where REM falls between N3 (0) and wake (1). REM is the key
      test: dreaming brings experience back while the body sleeps.
    """
    depth = {"W": 0, "N1": 1, "N2": 2, "N3": 3}
    keys = ["subject", "filter", "epoch_s", "family", "variant"]
    rows = []
    for key, g in features.groupby(keys, sort=False):
        v = {s: g.loc[g["stage"] == s, "value"].to_numpy() for s in ["W", "N1", "N2", "N3", "REM"]}
        auc = _auc(v["W"], v["N3"])
        nrem = g[g["stage"].isin(depth)]
        rho = spearmanr(nrem["stage"].map(depth), nrem["value"]).statistic if len(nrem) > 2 else np.nan
        med = {s: np.median(x) if len(x) else np.nan for s, x in v.items()}
        span = med["W"] - med["N3"]
        rem_index = (med["REM"] - med["N3"]) / span if np.isfinite(span) and span != 0 else np.nan
        rows.append(dict(zip(keys, key), separability=max(auc, 1 - auc), depth_rho=-rho,
                         rem_index=rem_index, **{f"median_{s}": med[s] for s in med},
                         **{f"n_{s}": len(v[s]) for s in v}))
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Per measure family: typical performance and how much it depends on the pipeline.

    First the median across subjects for each pipeline; then, across pipelines,
    the median (performance) and the min-max range (fragility).
    """
    per_pipeline = (metrics
                    .groupby(["family", "variant", "filter", "epoch_s"])[["separability", "depth_rho", "rem_index"]]
                    .median().reset_index())
    agg = per_pipeline.groupby("family").agg(
        separability=("separability", "median"),
        separability_range=("separability", lambda x: x.max() - x.min()),
        depth_rho=("depth_rho", "median"),
        rem_index=("rem_index", "median"),
        rem_index_range=("rem_index", lambda x: x.max() - x.min()),
        n_pipelines=("separability", "size"),
    )
    return agg.sort_values("separability", ascending=False)
