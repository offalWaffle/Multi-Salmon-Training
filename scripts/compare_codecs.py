#!/usr/bin/env python3
"""
Codec ceiling comparison: round-trip real piano notes through candidate neural
audio codecs and score each against the original with the eval metrics.

The "codec ceiling" in the adapter eval is the best an adapter working in that
codec's latent space can sound. Its artefacts are audible with DAC 44k, so
this compares alternatives before committing to re-encode the dataset.

One codec per invocation (memory stays flat; some codecs need their own venv):
    python scripts/compare_codecs.py run dac_rvq9
    python scripts/compare_codecs.py run dac_unquant
    <venv>/bin/python scripts/compare_codecs.py run same_s --repo-dir <clone>
    python scripts/compare_codecs.py summarize

Protocol: all 88 keys of --piano at --velocity, first 3 s, mono, peak-normalised
to 0.95 (as for training). Each codec gets the audio at its own rate/channels
(resampled, mono duplicated to stereo) and the output is brought back to
44.1 kHz mono. Metrics (src/eval/metrics.compare) on the first 2 s, like the
adapter eval. Writes output/eval/codec_compare/<codec>.csv, listen/ WAVs for a
few keys, and summary.md.
"""

import argparse
import json
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from src.eval import metrics as M  # noqa: E402

SR = 44100
LISTEN_MIDIS = (21, 28, 36, 45, 52, 60, 64, 69, 76, 84, 93, 100, 108)
REGISTERS = [('low 21-47', 21, 47), ('mid 48-71', 48, 71), ('high 72-108', 72, 108)]
HEADLINE = ['mrstft', 'hf_ratio_err_db', 'centroid_err_cents', 'envelope_err_db',
            'decay_rate_err_db_s', 'sub_f0_excess_db', 'wobble_excess_cents',
            'pitch_abs_cents', 'level_err_db']


def resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g, axis=-1)


# ---------------------------------------------------------------------------
# codecs: each has .sr, .channels, .info and roundtrip(torch [1, C, N]) -> [1, C, N']
# ---------------------------------------------------------------------------

class DAC44:
    """Descript Audio Codec 44 kHz. quantized=True is what the adapter uses now
    (all 9 RVQ codebooks); False feeds the continuous encoder output straight
    to the decoder (same 1024-d latent space, no quantisation error)."""
    sr, channels = 44100, 1

    def __init__(self, device, quantized):
        from src.models.conditioned_dac import load_pretrained_dac
        self.m = load_pretrained_dac(model_type='44khz', device=device)
        self.q = quantized
        self.info = f"1024-d @ {SR / 512:.1f} Hz, {'RVQ 9 codebooks' if quantized else 'continuous (no RVQ)'}"

    @torch.no_grad()
    def roundtrip(self, x):
        n = x.shape[-1]
        x = torch.nn.functional.pad(x, (0, (-n) % 512))
        z = self.m.encode(x)[0] if self.q else self.m.encoder(x)
        return self.m.decode(z)


class StableAudioTools:
    """A stable-audio-tools autoencoder: SAME-S / SAME-L (Stability, 2026) or
    the Stable Audio Open 1.0 VAE (Oobleck)."""
    channels = 2

    def __init__(self, device, name, weights_dir=None):
        if name == 'sao_vae':
            # gated on Hugging Face: pass --repo-dir holding vae_model_config.json +
            # vae_model.ckpt downloaded elsewhere, or be logged in with access
            from stable_audio_tools.models.factory import create_model_from_config
            from stable_audio_tools.models.utils import load_ckpt_state_dict
            if weights_dir:
                get = lambda f: str(Path(weights_dir) / f)
            else:
                from huggingface_hub import hf_hub_download
                get = lambda f: hf_hub_download('stabilityai/stable-audio-open-1.0', f)
            cfg = json.load(open(get('vae_model_config.json')))
            self.m = create_model_from_config(cfg)
            self.m.load_state_dict(load_ckpt_state_dict(get('vae_model.ckpt')))
        else:
            from stable_audio_tools import get_pretrained_model
            repo = {'same_s': 'stabilityai/SAME-S', 'same_l': 'stabilityai/SAME-L'}[name]
            self.m, cfg = get_pretrained_model(repo)
        self.m = self.m.to(device).eval().float()
        self.sr = int(cfg['sample_rate'])
        ds = getattr(self.m, 'downsampling_ratio', None)
        dim = getattr(self.m, 'latent_dim', '?')
        self.info = f"{dim}-d @ {self.sr / ds:.1f} Hz, continuous" if ds else 'continuous'
        self.ds = ds or 1

    @torch.no_grad()
    def roundtrip(self, x):
        n = x.shape[-1]
        x = torch.nn.functional.pad(x, (0, (-n) % self.ds))
        return self.m.decode_audio(self.m.encode_audio(x))


class SAME:
    """SAME-S / SAME-L (Stability AI, 2026) via the stable-audio-3 package:
    stereo 44.1 kHz, 256-d latent, 4096x compression."""
    sr, channels = 44100, 2

    def __init__(self, device, name):
        from stable_audio_3 import AutoencoderModel
        self.m = AutoencoderModel.from_pretrained(name.replace('_', '-'), device=device)
        self.info = f'256-d @ {44100 / 4096:.1f} Hz, continuous'

    @torch.no_grad()
    def roundtrip(self, x):
        n = x.shape[-1]
        x = torch.nn.functional.pad(x, (0, (-n) % 4096))
        y = self.m.decode(self.m.encode(x, self.sr))
        return y if y.dim() == 3 else y[None]


class EarVAE2:
    """EAR VAE2 (earlab, Apache-2.0): 48 kHz stereo, 128-d @ 25 Hz."""
    sr, channels = 48000, 2
    info = '128-d @ 25 Hz, continuous'

    def __init__(self, device, repo_dir):
        sys.path.insert(0, str(repo_dir))
        from huggingface_hub import hf_hub_download
        from ear_vae2 import EarVAE2 as Model
        cfg = json.load(open(hf_hub_download('earlab/EAR_VAE2', 'config.json')))['model']['gen']['config']
        self.m = Model(cfg)
        ck = torch.load(hf_hub_download('earlab/EAR_VAE2', 'weights/ear_vae2.pt'), map_location='cpu')
        self.m.load_state_dict(ck['gen'] if 'gen' in ck else ck)
        self.m = self.m.to(device).eval()

    @torch.no_grad()
    def roundtrip(self, x):
        xp, n = self.m.preprocess_audio(x)
        z = self.m.encode_audio(xp, chunked=False, deterministic=True)
        return self.m.decode_audio(z, chunked=False)[:, :, :n]


def make_codec(name, device, repo_dir=None):
    if name == 'dac_rvq9':
        return DAC44(device, quantized=True)
    if name == 'dac_unquant':
        return DAC44(device, quantized=False)
    if name in ('same_s', 'same_l'):
        return SAME(device, name)
    if name == 'sao_vae':
        return StableAudioTools(device, name, repo_dir)
    if name == 'ear_vae2':
        return EarVAE2(device, repo_dir)
    sys.exit(f'unknown codec {name}')


# ---------------------------------------------------------------------------

def load_note(raw_dir, piano, midi, vel, dur_s):
    hits = sorted((raw_dir / piano).glob(f'*_{midi:03d}_v{vel:03d}.wav'))
    if not hits:
        return None
    x, sr = sf.read(str(hits[0]), always_2d=True)
    x = resample(x.mean(axis=1), sr, SR)
    n = int(dur_s * SR)
    x = np.pad(x[:n], (0, max(0, n - len(x))))
    peak = np.abs(x).max()
    return x * (0.95 / peak) if peak > 0 else x


def run(args):
    out = Path(args.out_dir)
    (out / 'listen').mkdir(parents=True, exist_ok=True)
    device = args.device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    t0 = time.time()
    codec = make_codec(args.codec, device, args.repo_dir)
    print(f'{args.codec}: {codec.info} | sr {codec.sr} | ch {codec.channels} | {device} '
          f'| load {time.time() - t0:.0f}s')
    rows, t0 = [], time.time()
    for midi in range(21, 109):
        x = load_note(Path(args.raw_dir), args.piano, midi, args.velocity, 3.0)
        if x is None:
            continue
        y = resample(x, SR, codec.sr)
        t = torch.from_numpy(np.stack([y] * codec.channels)).float()[None].to(device)
        r = codec.roundtrip(t)[0].float().cpu().numpy().mean(axis=0)
        r = resample(r.astype(np.float64), codec.sr, SR)[:len(x)]
        r = np.pad(r, (0, len(x) - len(r)))
        n2 = 2 * SR
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        m = M.compare(r[:n2], x[:n2], SR, target_hz=f0)
        m['pitch_abs_cents'] = abs(m['pitch_offset_cents'])
        rows.append({'codec': args.codec, 'midi': midi, **m})
        if midi in LISTEN_MIDIS:
            d = out / 'listen' / f'{midi:03d}'
            d.mkdir(exist_ok=True)
            sf.write(d / 'gt.wav', x.astype(np.float32), SR)
            sf.write(d / f'{args.codec}.wav', r.astype(np.float32), SR)
    pd.DataFrame(rows).to_csv(out / f'{args.codec}.csv', index=False)
    (out / f'{args.codec}.json').write_text(json.dumps({'info': codec.info, 'sr': codec.sr,
                                                       'channels': codec.channels}))
    print(f'{len(rows)} notes in {time.time() - t0:.0f}s -> {out / (args.codec + ".csv")}')


def summarize(args):
    out = Path(args.out_dir)
    dfs = [pd.read_csv(p) for p in sorted(out.glob('*.csv'))]
    if not dfs:
        sys.exit('nothing to summarize')
    df = pd.concat(dfs)
    info = {p.stem: json.loads(p.read_text())['info'] for p in out.glob('*.json')}

    def table(g, keys):
        cols = [c for c in HEADLINE if c in g.columns]
        agg = g.groupby(keys)[cols].mean()
        agg['wobble_excess_cents'] = g.groupby(keys)['wobble_excess_cents'].median()
        lines = ['| ' + ' | '.join(keys + cols) + ' |', '|' + '---|' * (len(keys) + len(cols))]
        for k, row in agg.iterrows():
            k = k if isinstance(k, tuple) else (k,)
            lines.append('| ' + ' | '.join(map(str, k)) + ' | ' + ' | '.join(f'{v:.2f}' for v in row) + ' |')
        return lines

    df['register'] = pd.cut(df['midi'], [20, 47, 71, 108], labels=[r[0] for r in REGISTERS])
    md = ['# Codec ceiling comparison', '',
          f'{args.piano} v{args.velocity:03d}, all keys, first 2 s, round trip vs the original WAV. '
          'Lower |value| is better; wobble_excess_cents is a median.', '',
          '| codec | latent |', '|---|---|', *[f'| {k} | {v} |' for k, v in sorted(info.items())], '',
          '## Overall', '', *table(df, ['codec']), '',
          '## By register', '', *table(df, ['codec', 'register']), '',
          f'Listening files: `{out}/listen/<midi>/<codec>.wav` (+ gt.wav).', '']
    (out / 'summary.md').write_text('\n'.join(md))
    print('\n'.join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['run', 'summarize'])
    ap.add_argument('codec', nargs='?')
    ap.add_argument('--piano', default='German_Concert_for_salmon')
    ap.add_argument('--velocity', type=int, default=80)
    ap.add_argument('--raw-dir', default=str(project_root / 'data/raw/synthetic/piano'))
    ap.add_argument('--out-dir', default=str(project_root / 'output/eval/codec_compare'))
    ap.add_argument('--repo-dir', default=None, help='ear_vae2: cloned code; sao_vae: dir with the downloaded VAE files')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    if args.mode == 'run':
        if not args.codec:
            sys.exit('run needs a codec name')
        run(args)
    else:
        summarize(args)


if __name__ == '__main__':
    main()
