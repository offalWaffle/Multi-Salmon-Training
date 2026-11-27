"""Non-neural reference systems the adapter has to beat."""

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


def resample_pitch_shift(x, semitones, length=None):
    """Naive sampler-style pitch shift: play the source faster/slower.

    Exact tuning, but formants, attack and decay all scale with the ratio - the
    classic "chipmunk" artefact the adapter exists to avoid. This is what a
    sampler does when one sample is stretched across many keys.
    """
    ratio = Fraction(2.0 ** (-semitones / 12.0)).limit_denominator(2000)
    y = resample_poly(np.asarray(x, dtype=np.float64), ratio.numerator, ratio.denominator)
    if length is not None:
        y = y[:length] if len(y) >= length else np.pad(y, (0, length - len(y)))
    return y
