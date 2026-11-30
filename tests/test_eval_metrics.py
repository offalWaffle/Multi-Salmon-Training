"""Sanity checks for src/eval on synthetic piano-like tones.  Run: python -m unittest tests.test_eval_metrics"""

import unittest

import numpy as np

from src.eval import metrics as M
from src.eval.baselines import resample_pitch_shift

SR = 44100


def tone(f0, dur=2.0, tau=0.5, n_partials=12, B=2e-4, sr=SR):
    """Inharmonic, exponentially decaying partials - a crude struck string."""
    t = np.arange(int(dur * sr)) / sr
    x = np.zeros_like(t)
    for k in range(1, n_partials + 1):
        fk = k * f0 * np.sqrt(1 + B * k * k)
        if fk < sr / 2:
            x += np.sin(2 * np.pi * fk * t) / k
    return 0.5 * x * np.exp(-t / tau) / np.abs(x).max()


class TestMetrics(unittest.TestCase):
    def test_identical_is_zero(self):
        x = tone(220.0)
        m = M.compare(x, x, SR, target_hz=220.0)
        self.assertAlmostEqual(m['pitch_offset_cents'], 0.0, delta=1.0)
        self.assertAlmostEqual(m['mrstft'], 0.0, places=6)
        self.assertAlmostEqual(m['envelope_err_db'], 0.0, places=6)
        self.assertAlmostEqual(m['level_err_db'], 0.0, places=6)
        self.assertEqual(m['octave_error'], 0.0)

    def test_pitch_offset(self):
        for f0 in (55.0, 261.6, 1760.0):
            for cents in (30.0, -100.0):
                got = M.pitch_offset_cents(tone(f0 * 2 ** (cents / 1200)), tone(f0), SR)
                self.assertAlmostEqual(got, cents, delta=4.0, msg=f'f0={f0} cents={cents}')

    def test_octave_error_detected(self):
        m = M.compare(tone(220.0, n_partials=4), tone(440.0, n_partials=4), SR, target_hz=440.0)
        self.assertEqual(m['octave_error'], 1.0)

    def test_level_error(self):
        x = tone(330.0)
        self.assertAlmostEqual(M.level_error_db(0.5 * x, x), -6.02, delta=0.01)

    def test_decay_rate(self):
        # amplitude e^{-t/tau} -> -20*log10(e)/tau dB/s
        got = M.decay_rate_db_per_s(tone(440.0, tau=0.5), SR)
        self.assertAlmostEqual(got, -8.686 / 0.5, delta=1.0)

    def test_duller_reads_negative_hf(self):
        bright, dull = tone(880.0, n_partials=20), tone(880.0, n_partials=3)
        self.assertLess(M.hf_ratio_err_db(dull, bright, SR), -10.0)
        self.assertLess(M.centroid_err_cents(dull, bright, SR), 0.0)

    def test_sub_f0_hum_detected(self):
        ref = tone(330.0)
        t = np.arange(len(ref)) / SR
        hummed = ref + 0.5 * np.max(np.abs(ref)) * np.sin(2 * np.pi * 98.0 * t) * np.exp(-t / 0.5)
        self.assertLess(abs(M.sub_f0_excess_db(ref, ref, SR, 330.0)), 1e-6)
        self.assertGreater(M.sub_f0_excess_db(hummed, ref, SR, 330.0), 20.0)

    def test_pitch_wobble(self):
        t = np.arange(2 * SR) / SR
        def note(f0, cents):
            y = 0
            for k in range(1, 10):
                inst = k * f0 * 2 ** (cents / 1200 * np.sin(2 * np.pi * 5.0 * t))
                y = y + np.sin(2 * np.pi * np.cumsum(inst) / SR) / k * np.exp(-t * (1 + 0.3 * k))
            return y
        self.assertLess(M.pitch_wobble_cents(note(262.0, 0), SR, 262.0), 0.5)
        # +-10 cent sine vibrato -> RMS 7.07 cents
        self.assertAlmostEqual(M.pitch_wobble_cents(note(262.0, 10), SR, 262.0), 7.07, delta=1.0)

    def test_resample_baseline_tuning(self):
        src = tone(220.0, dur=3.0)
        for st in (-7, 2, 12):
            y = resample_pitch_shift(src, st, length=2 * SR)
            ref = tone(220.0 * 2 ** (st / 12), dur=2.0)
            self.assertAlmostEqual(M.pitch_offset_cents(y, ref, SR), 0.0, delta=4.0, msg=f'st={st}')

    def test_mrstft_audible_ignores_noise_floor(self):
        x = tone(220.0)
        rng = np.random.default_rng(0)
        hiss = x + 10 ** (-80 / 20) * np.abs(x).max() * rng.standard_normal(len(x))   # 80 dB down
        fast = M.level_match(tone(220.0, tau=0.12), x)
        # plain mrstft punishes the inaudible hiss; the audible version barely moves
        self.assertGreater(M.mrstft_distance(hiss, x), 0.3)
        self.assertLess(M.mrstft_distance(hiss, x, floor_db=60), 0.05)
        # an audible fault (much faster decay) still counts
        self.assertGreater(M.mrstft_distance(fast, x, floor_db=60), 0.3)

if __name__ == '__main__':
    unittest.main()

