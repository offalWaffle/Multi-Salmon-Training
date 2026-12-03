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

    # --- harmonic structure: octave check, noise between partials, sub-octave tone ---

    @staticmethod
    def _floor(x, db=-70.0, seed=0):
        """A real recording's noise floor, so 'excess' is measured against something."""
        rng = np.random.default_rng(seed)
        return x + 10 ** (db / 20) * np.abs(x).max() * rng.standard_normal(len(x))

    def test_harmonic_octave_errors(self):
        ref = self._floor(tone(440.0))
        for pred, want, why in [(self._floor(tone(220.0), seed=1), 1.0, 'octave down'),
                                (self._floor(tone(880.0), seed=1), 1.0, 'octave up'),
                                (self._floor(tone(440.0), seed=1), 0.0, 'same note')]:
            m = M.compare(pred, ref, SR, target_hz=440.0)
            self.assertEqual(m['octave_error'], want, why)
        # top of the keyboard: no false alarm where pYIN breaks down
        top = self._floor(tone(4186.0, n_partials=4))
        self.assertEqual(M.compare(self._floor(tone(4186.0, n_partials=4), seed=1), top, SR,
                                   target_hz=4186.0)['octave_error'], 0.0)

    def test_weak_odd_partials_not_octave_error(self):
        # like the real G1/G#1: odd partials ~9 dB under the even ones; a further
        # 3 dB loss must not read as an octave up
        def weak_odd(f0, odd_db):
            t = np.arange(2 * SR) / SR
            x = sum((10 ** (odd_db / 20) if k % 2 else 1.0) * np.sin(2 * np.pi * k * f0 * t) / k
                    for k in range(1, 13))
            return self._floor(0.5 * x * np.exp(-t / 0.5) / np.abs(x).max())
        m = M.compare(weak_odd(49.0, -12.0), weak_odd(49.0, -9.0), SR, target_hz=49.0)
        self.assertEqual(m['octave_error'], 0.0)
        # a resampled low note: even-heavy (odd -6 dB) where the real note is odd-heavy
        m = M.compare(weak_odd(523.0, -6.0), weak_odd(523.0, +15.0), SR, target_hz=523.0)
        self.assertEqual(m['octave_error'], 0.0)

    def test_loud_noise_not_octave_down(self):
        # broadband noise nearly as loud as the partials is noise, not a sub-octave tone
        ref = self._floor(tone(1760.0))
        m = M.compare(self._floor(tone(1760.0), db=-12.0, seed=1), ref, SR, target_hz=1760.0)
        self.assertEqual(m['octave_error'], 0.0)
        self.assertGreater(m['interpartial_excess_db'], 30.0)

    def test_interpartial_noise_detected(self):
        for f0 in (55.0, 440.0, 1760.0):
            ref = self._floor(tone(f0))
            noisy = self._floor(tone(f0), db=-35.0, seed=1)
            m = M.compare(noisy, ref, SR, target_hz=f0)
            self.assertGreater(m['interpartial_excess_db'], 15.0, f'f0={f0}')
            self.assertLess(abs(m['subharmonic_excess_db']), 5.0, f'f0={f0}: noise is not a tone')
            self.assertEqual(m['octave_error'], 0.0, f'f0={f0}')
            same = M.compare(self._floor(tone(f0), seed=1), ref, SR, target_hz=f0)
            self.assertLess(abs(same['interpartial_excess_db']), 3.0, f'f0={f0}')

    def test_subharmonic_tone_detected(self):
        for f0 in (55.0, 440.0):
            ref = self._floor(tone(f0))
            growl = self._floor(tone(f0) + 0.1 * tone(f0 / 2), seed=1)   # f0/2 series ~20 dB down
            m = M.compare(growl, ref, SR, target_hz=f0)
            self.assertGreater(m['subharmonic_excess_db'], 10.0, f'f0={f0}')
            self.assertEqual(m['octave_error'], 0.0, f'f0={f0}: too weak to change the pitch')

    # --- tail: noise and flutter that only appear as the note decays ---

    @staticmethod
    def _long(f0, dur=4.0, tau=1.2, seed=0):
        return TestMetrics._floor(tone(f0, dur=dur, tau=tau), db=-90.0, seed=seed)

    def test_tail_identical_is_zero(self):
        x = self._long(220.0)
        m = M.compare(x, x, SR, target_hz=220.0)
        for k in ('tail_interpartial_excess_db', 'tail_flutter_excess_db', 'tail_spectral_err'):
            self.assertAlmostEqual(m[k], 0.0, places=6, msg=k)

    def test_tail_noise_detected(self):
        for f0 in (65.4, 440.0, 1760.0):
            ref = self._long(f0)
            # constant noise ~55 dB under the peak fills the gaps between partials
            # once the note has decayed
            rng = np.random.default_rng(3)
            noisy = ref + 10 ** (-55 / 20) * np.abs(ref).max() * rng.standard_normal(len(ref))
            m = M.compare(noisy, ref, SR, target_hz=f0)
            self.assertGreater(m['tail_interpartial_excess_db'], 10.0, f'f0={f0}')
            self.assertGreater(m['tail_spectral_err'], 0.05, f'f0={f0}')
            same = M.compare(self._long(f0, seed=1), ref, SR, target_hz=f0)
            self.assertLess(abs(same['tail_interpartial_excess_db']), 3.0, f'f0={f0}')

    def test_tail_flutter_detected_slow_beating_ignored(self):
        ref = self._long(262.0)
        t = np.arange(len(ref)) / SR
        def am(f_mod, depth_db):
            g = 10 ** (depth_db / 20 * np.sin(2 * np.pi * f_mod * t))
            return ref * g
        self.assertGreater(M.compare(am(10.77, 1.5), ref, SR, target_hz=262.0)['tail_flutter_excess_db'], 0.5)
        self.assertLess(abs(M.compare(am(1.5, 1.5), ref, SR, target_hz=262.0)['tail_flutter_excess_db']), 0.2)
        self.assertLess(abs(M.compare(self._long(262.0, seed=1), ref, SR, target_hz=262.0)['tail_flutter_excess_db']), 0.2)

    def test_tail_nan_when_short_or_decayed(self):
        short = self._long(440.0, dur=1.3)
        self.assertTrue(np.isnan(M.compare(short, short, SR, target_hz=440.0)['tail_interpartial_excess_db']))
        gone = self._floor(tone(440.0, dur=4.0, tau=0.05), db=-90.0)    # ~ -87 dB/s: in the floor by 1 s
        m = M.compare(self._floor(tone(440.0, dur=4.0, tau=0.05), db=-90.0, seed=1), gone, SR, target_hz=440.0)
        self.assertTrue(np.isnan(m['tail_flutter_excess_db']))


if __name__ == '__main__':
    unittest.main()

