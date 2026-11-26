"""EEG markers of conscious state.

Every function takes a 1-D signal (one epoch, one channel) and returns a float.
Spectral measures also have a batched version that works on a 2-D array
(n_epochs, n_times) so the power spectrum is computed only once.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import welch

try:  # optional speed-up
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


# ---------------------------------------------------------------------------
# Lempel-Ziv complexity
# ---------------------------------------------------------------------------

@njit(cache=True)
def _lz76(s: np.ndarray) -> int:
    """Number of distinct patterns in a binary sequence (Kaspar & Schuster, 1987)."""
    n = s.shape[0]
    if n < 2:
        return n
    i, k, l = 0, 1, 1
    c, k_max = 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    return c


def lempel_ziv(x: np.ndarray, threshold: str = "median", normalize: bool = True) -> float:
    """Lempel-Ziv complexity (LZc) of a signal binarised around its median or mean.

    Normalised so that white noise gives values close to 1 and a perfectly
    regular signal gives values close to 0.
    """
    x = np.asarray(x, dtype=float)
    if threshold == "median":
        thr = np.median(x)
    elif threshold == "mean":
        thr = np.mean(x)
    else:
        raise ValueError("threshold must be 'median' or 'mean'")
    s = (x > thr).astype(np.uint8)
    c = _lz76(s)
    if not normalize:
        return float(c)
    n = len(s)
    return float(c * math.log2(n) / n)


# ---------------------------------------------------------------------------
# Permutation entropy
# ---------------------------------------------------------------------------

def permutation_entropy(x: np.ndarray, order: int = 3, delay: int = 1, normalize: bool = True) -> float:
    """Permutation entropy (Bandt & Pompe, 2002).

    Counts how often each ordinal pattern of `order` consecutive samples
    appears. 1 = all patterns equally likely (noise), 0 = a single pattern.
    """
    x = np.asarray(x, dtype=float)
    span = (order - 1) * delay + 1
    if len(x) < span:
        raise ValueError("signal shorter than the embedding window")
    windows = np.lib.stride_tricks.sliding_window_view(x, span)[:, ::delay]
    ranks = np.argsort(windows, axis=1, kind="stable")
    codes = (ranks * (order ** np.arange(order))).sum(axis=1)
    _, counts = np.unique(codes, return_counts=True)
    p = counts / counts.sum()
    h = float(-(p * np.log2(p)).sum())
    if normalize:
        h /= math.log2(math.factorial(order))
    return h


# ---------------------------------------------------------------------------
# Spectral measures
# ---------------------------------------------------------------------------

_EPS = 1e-30


def psd(x: np.ndarray, sfreq: float, seg_seconds: float = 4.0):
    """Welch power spectrum. Works on 1-D or 2-D (epochs x time) input."""
    x = np.asarray(x, dtype=float)
    nperseg = min(x.shape[-1], int(seg_seconds * sfreq))
    return welch(x, fs=sfreq, nperseg=nperseg, axis=-1)


def spectral_exponent_from_psd(freqs, pxx, fit_range=(30.0, 45.0)) -> np.ndarray:
    """Slope of the log-log power spectrum inside `fit_range`.

    More negative = steeper 1/f decay. Proposed as a marker of arousal /
    excitation-inhibition balance (Gao et al., 2017; Lendner et al., 2020).
    """
    mask = (freqs >= fit_range[0]) & (freqs <= fit_range[1])
    if mask.sum() < 3:
        raise ValueError("fit_range does not contain enough frequency bins")
    lf = np.log10(freqs[mask])
    lp = np.log10(np.atleast_2d(pxx)[:, mask] + _EPS)
    # least-squares slope for every epoch at once
    lf_c = lf - lf.mean()
    slopes = (lp - lp.mean(axis=1, keepdims=True)) @ lf_c / (lf_c @ lf_c)
    return slopes


def spectral_entropy_from_psd(freqs, pxx, band=(0.5, 45.0)) -> np.ndarray:
    """Normalised Shannon entropy of the power spectrum inside `band`."""
    mask = (freqs >= band[0]) & (freqs <= band[1])
    p = np.atleast_2d(pxx)[:, mask]
    p = p / (p.sum(axis=1, keepdims=True) + _EPS)
    h = -(p * np.log2(p + _EPS)).sum(axis=1)
    return h / np.log2(mask.sum())


def relative_band_power_from_psd(freqs, pxx, band=(0.5, 4.0), total=(0.5, 45.0)) -> np.ndarray:
    """Fraction of power in `band` (default: delta) relative to `total`.

    Classic, simple baseline: any fancy complexity measure should beat it.
    """
    pxx = np.atleast_2d(pxx)
    b = (freqs >= band[0]) & (freqs < band[1])
    t = (freqs >= total[0]) & (freqs < total[1])
    return pxx[:, b].sum(axis=1) / (pxx[:, t].sum(axis=1) + _EPS)


def spectral_exponent(x, sfreq, fit_range=(30.0, 45.0)) -> float:
    f, p = psd(x, sfreq)
    return float(spectral_exponent_from_psd(f, p, fit_range)[0])


def spectral_entropy(x, sfreq, band=(0.5, 45.0)) -> float:
    f, p = psd(x, sfreq)
    return float(spectral_entropy_from_psd(f, p, band)[0])


def relative_band_power(x, sfreq, band=(0.5, 4.0), total=(0.5, 45.0)) -> float:
    f, p = psd(x, sfreq)
    return float(relative_band_power_from_psd(f, p, band, total)[0])
