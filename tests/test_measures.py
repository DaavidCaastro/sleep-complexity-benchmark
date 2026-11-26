import numpy as np
import pandas as pd
import pytest

from scbench import measures as m
from scbench.multiverse import compute_features, subject_metrics

RNG = np.random.default_rng(42)
SF = 100.0


def test_lzc_noise_high_sine_low():
    noise = RNG.standard_normal(3000)
    sine = np.sin(2 * np.pi * 1.0 * np.arange(3000) / SF)
    assert m.lempel_ziv(noise) > 0.85
    assert m.lempel_ziv(sine) < 0.2


def test_lzc_raw_count_bounds():
    s = np.array([0, 1] * 50, dtype=np.uint8)
    assert m._lz76(s) <= 4  # a periodic sequence has very few new patterns
    assert m._lz76(np.zeros(100, dtype=np.uint8)) <= 2


def test_permutation_entropy_extremes():
    assert m.permutation_entropy(RNG.standard_normal(20000), order=3) > 0.98
    assert m.permutation_entropy(np.arange(1000.0), order=4) == pytest.approx(0.0)


def _power_law_noise(beta, n=60000):
    """Noise whose power spectrum falls as 1/f^beta."""
    f = np.fft.rfftfreq(n, 1 / SF)
    spec = np.fft.rfft(RNG.standard_normal(n))
    spec[1:] /= f[1:] ** (beta / 2)
    spec[0] = 0
    return np.fft.irfft(spec, n)


@pytest.mark.parametrize("beta", [1.0, 2.0, 3.0])
def test_spectral_exponent_recovers_slope(beta):
    x = _power_law_noise(beta)
    assert m.spectral_exponent(x, SF, (30, 45)) == pytest.approx(-beta, abs=0.3)


def test_relative_delta_of_slow_wave():
    t = np.arange(3000) / SF
    assert m.relative_band_power(np.sin(2 * np.pi * 2 * t), SF) > 0.95
    assert m.relative_band_power(np.sin(2 * np.pi * 20 * t), SF) < 0.05


def test_spectral_entropy_range():
    assert 0.9 < m.spectral_entropy(RNG.standard_normal(3000), SF) <= 1.0
    t = np.arange(3000) / SF
    assert m.spectral_entropy(np.sin(2 * np.pi * 10 * t), SF) < 0.5


def test_compute_features_shape():
    data = RNG.standard_normal((5, 3000))
    feats = compute_features(data, SF)
    assert feats.shape[0] == 5
    assert feats.notna().all().all()


def test_subject_metrics_rem_index():
    # synthetic marker: W=1, N3=0, REM=0.5 -> rem_index 0.5, perfect separability
    rows = []
    for stage, val in [("W", 1.0), ("N1", 0.8), ("N2", 0.4), ("N3", 0.0), ("REM", 0.5)]:
        for _ in range(20):
            rows.append(dict(stage=stage, value=val + RNG.normal(0, 0.01), family="X", variant="v",
                             filter="none", epoch_s=30.0, subject=0))
    met = subject_metrics(pd.DataFrame(rows)).iloc[0]
    assert met["separability"] == pytest.approx(1.0)
    assert met["rem_index"] == pytest.approx(0.5, abs=0.05)
    assert met["depth_rho"] > 0.9
