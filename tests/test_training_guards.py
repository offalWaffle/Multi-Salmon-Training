"""Divergence guard, step checkpoints and per-step LR.  Run: python -m unittest tests.test_training_guards"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.training.dac_adapter_trainer import (DACAdapterTrainer, DivergenceGuard, TrainingDiverged,
                                              _envelope_loss, _multires_stft_loss, _tail_stft_loss)


def feed(guard, values, start=0):
    for i, v in enumerate(values):
        if guard.update(float(v), start + i):
            return start + i
    return None


class TestDivergenceGuard(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def noisy(self, n, mean=1.0, sd=0.12):
        return mean + sd * self.rng.standard_normal(n)

    def test_stable_noisy_loss_never_trips(self):
        # experiment 6/7 before the blow-up: STFT ~0.8-1.3 per batch
        self.assertIsNone(feed(DivergenceGuard(), self.noisy(20000)))

    def test_slow_improvement_never_trips(self):
        self.assertIsNone(feed(DivergenceGuard(), np.linspace(1.2, 0.6, 5000) + self.noisy(5000, 0, 0.1)))

    def test_isolated_spikes_never_trip(self):
        x = self.noisy(5000)
        x[1000::300] = 6.0                      # one bad batch every 300 steps
        x[3000:3040] = 4.0                      # a 40-step bad patch, recovers
        self.assertIsNone(feed(DivergenceGuard(), x))

    def test_experiment7_blowup_trips_soon_with_onset(self):
        x = np.concatenate([self.noisy(3457), self.noisy(1000, 6.0, 1.5)])
        g = DivergenceGuard()
        tripped = feed(g, x)
        self.assertIsNotNone(tripped)
        self.assertLessEqual(tripped, 3457 + 60)
        self.assertEqual(g.onset_step, 3457)

    def test_nan_counts_as_high(self):
        x = np.concatenate([self.noisy(500), np.full(60, np.nan)])
        self.assertIsNotNone(feed(DivergenceGuard(), x))

    def test_no_trip_during_warmup(self):
        x = np.concatenate([self.noisy(10), self.noisy(100, 5.0)])
        self.assertIsNone(feed(DivergenceGuard(warmup=200), x))


class _Codec(torch.nn.Module):
    sample_rate, hop = 44100, 512


class TestTrainerWiring(unittest.TestCase):
    """Run the real train loop on a tiny adapter with random latents (CPU)."""

    def make(self, tmp, **train_extra):
        cfg = {
            'model': {'inner_dim': 32, 'num_residual_blocks': 1, 'pitch_embed_dim': 16, 'dac_latent_dim': 8},
            'training': {'learning_rate': 1e-3, 'min_lr': 1e-6, 'num_epochs': 1, 'pitch_probe_weight': 0.0,
                         **train_extra},
            'checkpoint': {'save_every_n_epochs': 1, 'save_every_n_steps': 5},
            'checkpoint_dir': str(Path(tmp) / 'ck'), 'log_dir': str(Path(tmp) / 'log'),
        }
        return DACAdapterTrainer(cfg, dac_model=_Codec(), device='cpu')

    @staticmethod
    def loader(n=12):
        g = torch.Generator().manual_seed(0)
        return [{'src_latent': torch.randn(2, 8, 6, generator=g), 'tgt_latent': torch.randn(2, 8, 6, generator=g),
                 'src_midi': torch.tensor([60, 62]), 'tgt_midi': torch.tensor([64, 65])} for _ in range(n)]

    def test_step_checkpoints_and_per_step_lr(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = self.make(tmp, lr_schedule_per_step=True)
            t.validate = lambda loader: {k: 0.0 for k in ('loss', 'recon_loss', 'direction_loss', 'magnitude_loss',
                                                          'probe_loss', 'stft_loss', 'pitch_loss', 'probe_acc',
                                                          'src_probe_acc')}
            t.train(self.loader(12), None, num_epochs=1)
            names = sorted(p.name for p in Path(tmp, 'ck').glob('*.pt'))
            self.assertIn('checkpoint_step_5.pt', names)
            self.assertIn('checkpoint_step_10.pt', names)
            # decayed to min_lr within the one epoch
            self.assertAlmostEqual(t.optimizer.param_groups[0]['lr'], 1e-6, delta=1e-7)

    def test_divergence_deletes_recent_checkpoints_and_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = self.make(tmp)
            ck = Path(tmp, 'ck')
            for s in (100, 200, 300, 400):
                (ck / f'checkpoint_step_{s}.pt').write_bytes(b'x')
            t.guard = DivergenceGuard()
            t.guard.onset_step, t.guard.avg = 380, 1.0
            with self.assertRaises(TrainingDiverged):
                t._on_divergence()
            self.assertEqual(sorted(p.name for p in ck.glob('*.pt')),
                             ['checkpoint_step_100.pt', 'checkpoint_step_200.pt'])


class TestSTFTWeights(unittest.TestCase):
    def test_weighted_mean(self):
        g = torch.Generator().manual_seed(0)
        a, b = torch.randn(2, 44100, generator=g), torch.randn(2, 44100, generator=g)
        sizes = (512, 1024, 2048, 4096, 8192)
        terms = [float(_multires_stft_loss(a, b, (n,))) for n in sizes]
        self.assertAlmostEqual(float(_multires_stft_loss(a, b, sizes)), np.mean(terms), places=4)
        w = [1, 1, 1, 2, 2]
        self.assertAlmostEqual(float(_multires_stft_loss(a, b, sizes, weights=w)),
                               np.dot(w, terms) / sum(w), places=4)
        self.assertEqual(float(_multires_stft_loss(a, a, sizes, weights=w)), 0.0)


class TestTailLosses(unittest.TestCase):
    @staticmethod
    def note(f0=220.0, dur=3.0, tau=0.5, sr=44100):
        t = torch.arange(int(dur * sr)) / sr
        x = sum(torch.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 9))
        return (x * torch.exp(-t / tau))[None]

    def test_zero_on_identical_and_gradients_finite(self):
        x = self.note()
        self.assertLess(float(_tail_stft_loss(x, x)), 1e-3)
        self.assertEqual(float(_envelope_loss(x, x)), 0.0)
        p = (x + 1e-3 * torch.randn_like(x)).requires_grad_(True)
        (_tail_stft_loss(p, x) + _envelope_loss(p, x)).backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_tail_noise_raises_loss_monotonically(self):
        # (How it compares with the global loss is checked on real recordings, not
        # here: a synthetic tone's perfectly silent floor misleads the global
        # loss's absolute log floor.)
        x = self.note()
        g = torch.Generator().manual_seed(0)
        ref = x + 1e-5 * torch.randn(x.shape, generator=g)           # a recording's noise floor
        vals = []
        for lvl in (0.0, 3e-3, 1e-2, 3e-2):
            y = ref.clone()
            y[..., int(1.5 * 44100):] += lvl * torch.randn(int(1.5 * 44100), generator=g)
            vals.append(float(_tail_stft_loss(y, ref)))
        self.assertEqual(vals, sorted(vals))
        self.assertGreater(vals[-1], 10 * max(vals[0], 1e-3))

    def test_envelope_catches_flutter(self):
        x = self.note()
        t = torch.arange(x.shape[-1]) / 44100
        flut = x * 10 ** (1.0 / 20 * torch.sin(2 * np.pi * 10.77 * t))
        self.assertGreater(float(_envelope_loss(flut, x)), 0.01)

    def test_near_silent_frames_excluded(self):
        # after the damper the target is ~-90 dB; garbage there must not dominate
        x = self.note(tau=0.15)                                     # -58 dB/s: in the floor by ~1.2 s
        y = x.clone(); y[..., int(2.0 * 44100):] += 1e-6 * torch.randn(int(1.0 * 44100))
        self.assertLess(float(_tail_stft_loss(y, x)), 0.05)


if __name__ == '__main__':
    unittest.main()
