"""sleep-complexity-benchmark: do EEG 'information' markers track conscious state?"""

from .measures import (lempel_ziv, permutation_entropy, relative_band_power,
                       spectral_entropy, spectral_exponent)

__version__ = "0.1.0"
__all__ = ["lempel_ziv", "permutation_entropy", "spectral_exponent",
           "spectral_entropy", "relative_band_power"]
