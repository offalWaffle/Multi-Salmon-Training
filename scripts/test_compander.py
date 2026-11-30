#!/usr/bin/env python3
"""
Does a reversible decay compander help SAME-L on quiet note tails?  (codec only, no training)

The idea: before encoding, divide the note by a smooth gain curve g(t) that flattens
its decay (attack untouched, boost capped), so the codec sees the tail at full level;
after decoding, multiply g(t) back. An adapter would predict g(t) as one extra value
per latent frame. This measures the ceiling of that scheme with the true g(t):

    plain       x -> codec -> y                                  (current setup)
    comp        x/g -> codec -> * g, g smoothed at 50 ms         (oracle curve)
    comp_frame  same, g sampled at the latent frame rate and linearly interpolated
                in dB: what an adapter predicting one gain per frame could give
    dac_plain   DAC round trip, for reference

Scored over the full 4 s against the original note: mrstft_audible, envelope,
decay, wobble, hf, plus two tail measures:
    tail_err_db     RMS level error over the last 0.5 s (noise floor included)
    partial_tail_db mean |level error| of the note's partials over 2.5-4 s, for
                    partials within 50 dB of the strongest one there. This is the
                    one that says whether quiet *note* content survives.

Outputs (--out-dir): per_item.csv, summary.md, listen/ (ref / plain / comp_frame
at true level, and flat_* copies divided by the same g(t) so tail differences
are audible without turning the volume up).

    python scripts/test_compander.py --piano German_Concert_for_salmon
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.eval import metrics as M
from src.models.codecs import load_codec

SR = 44100
N = 4 * SR


def load_note(raw, piano, midi, vel):
    f = sorted((raw / piano).glob(f'*_{midi:03d}_v{vel:03d}.wav'))
    if not f:
        return None
    x, sr = sf.read(str(f[0]), always_2d=True)
    assert sr == SR, sr
    x = x.mean(1)[:N]
    x = np.pad(x, (0, N - len(x)))
    pk = np.abs(x).max()
    return x * 0.95 / pk if pk > 0 else None


def gain_curve(x, cap_db=40.0, smooth_s=0.05, frame_hop=None):
    """Decay-only gain (linear, per sample, <= 1): 1 up to the envelope peak, then
    follows the falling envelope (monotone, floored at -cap_db), smoothed.
    frame_hop: also sample it at that hop and interpolate (in dB) back."""
    win, hop = 2048, 256
    fr = M._frames(x, win, hop)
    env = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    p = int(np.argmax(env))
    g = np.zeros_like(env)
    g[p:] = np.minimum.accumulate(env[p:] - env[p])
    g = np.maximum(g, -cap_db)
    k = max(1, int(smooth_s * SR / hop))
    g = np.convolve(np.pad(g, (k, k), mode='edge'), np.ones(k) / k, mode='same')[k:-k]
    t_frames = (np.arange(len(g)) * hop + win / 2)
    t = np.arange(len(x))
    g_db = np.interp(t, t_frames, g)
    if frame_hop:
        centres = (np.arange(len(x) // frame_hop + 1) + 0.5) * frame_hop
        g_db = np.interp(t, centres, np.interp(centres, t, g_db))
    return 10 ** (g_db / 20)


def partial_levels(x, f0, a=2.5, b=4.0, max_k=40):
    seg = x[int(a * SR):int(b * SR)]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    fr = np.fft.rfftfreq(len(seg), 1 / SR)
    out = []
    for k in range(1, max_k + 1):
        fk = k * f0
        if fk > 16000:
            break
        half = max(4.0, min(0.03, 0.4 / k) * fk)
        m = np.abs(fr - fk) < half
        out.append(10 * np.log10(S[m].max() + 1e-20) if m.any() else -200.0)
    return np.array(out)


def partial_tail_db(p, r, f0, within_db=50.0):
    Lp, Lr = partial_levels(p, f0), partial_levels(r, f0)
    use = Lr > Lr.max() - within_db
    return float(np.mean(np.abs(Lp[use] - Lr[use]))) if use.any() else float('nan')


def tail_db(v):
    return 20 * np.log10(np.sqrt(np.mean(v[-SR // 2:] ** 2)) + 1e-12)


@torch.no_grad()
def roundtrip(codec, x, device):
    t = torch.from_numpy(x).float().view(1, 1, -1).to(device)
    return codec.decode(codec.encode(t))[0, 0, :len(x)].float().cpu().numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-dir', default='data/raw/synthetic/piano')
    ap.add_argument('--piano', default='German_Concert_for_salmon')
    ap.add_argument('--velocities', nargs='+', type=int, default=[40, 80, 120])
    ap.add_argument('--midi-step', type=int, default=3)
    ap.add_argument('--cap-db', type=float, default=40.0)
    ap.add_argument('--codec', default='same-l')
    ap.add_argument('--no-dac', action='store_true')
    ap.add_argument('--listen', nargs='*', type=int, default=[21, 33, 45, 57, 69, 81, 93])
    ap.add_argument('--out-dir', default='output/eval/compander')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / 'listen').mkdir(parents=True, exist_ok=True)
    raw = project_root / args.raw_dir
    codec = load_codec(args.codec, device=args.device)
    dac = None if args.no_dac else load_codec('dac', device=args.device)

    rows = []
    for vel in args.velocities:
        for midi in range(21, 109, args.midi_step):
            x = load_note(raw, args.piano, midi, vel)
            if x is None:
                continue
            f0 = 440 * 2 ** ((midi - 69) / 12)
            outs = {'plain': roundtrip(codec, x, args.device)}
            for name, fh in (('comp', None), ('comp_frame', codec.hop)):
                g = gain_curve(x, cap_db=args.cap_db, frame_hop=fh)
                u = x / g
                s = 0.95 / np.abs(u).max()
                outs[name] = roundtrip(codec, u * s, args.device) * g / s
            if dac is not None:
                outs['dac_plain'] = roundtrip(dac, x, args.device)
            for name, y in outs.items():
                c = M.compare(y, x, SR, target_hz=f0)
                p = M.level_match(y, x)
                rows.append(dict(variant=name, vel=vel, midi=midi,
                                 mrstft_audible=c['mrstft_audible'], mrstft=c['mrstft'],
                                 envelope=c['envelope_err_db'], decay=c['decay_rate_err_db_s'],
                                 wobble=c['wobble_excess_cents'], hf=c['hf_ratio_err_db'],
                                 tail_err_db=tail_db(p) - tail_db(x),
                                 partial_tail_db=partial_tail_db(p, x, f0)))
            if midi in args.listen and vel in (40, 80):
                g = gain_curve(x, cap_db=args.cap_db)
                for name, y in [('ref', x), ('plain', outs['plain']), ('comp_frame', outs['comp_frame'])]:
                    sf.write(out / 'listen' / f'm{midi:03d}_v{vel:03d}_{name}.wav', y.astype(np.float32), SR)
                    flat = y / g
                    sf.write(out / 'listen' / f'flat_m{midi:03d}_v{vel:03d}_{name}.wav',
                             (flat * 0.95 / np.abs(flat).max()).astype(np.float32), SR)
            print(f'v{vel} midi {midi} done', flush=True)

    df = pd.DataFrame(rows)
    df['reg'] = pd.cut(df.midi, [20, 47, 71, 108], labels=['low', 'mid', 'high'])
    df.to_csv(out / 'per_item.csv', index=False)
    cols = ['mrstft_audible', 'envelope', 'decay', 'wobble', 'hf', 'tail_err_db', 'partial_tail_db']
    order = [v for v in ('plain', 'comp', 'comp_frame', 'dac_plain') if v in set(df.variant)]
    t1 = df.groupby(['variant', 'vel'])[cols].median().round(2).reindex(order, level=0)
    t2 = df.groupby(['variant', 'reg'], observed=True)[cols].median().round(2).reindex(order, level=0)
    md = '\n'.join(['# Decay compander test', '',
                    f'{args.codec}, piano {args.piano}, every {args.midi_step} keys, cap {args.cap_db} dB. Medians.', '',
                    '## By velocity', '', '```', t1.to_string(), '```', '',
                    '## By register (all velocities)', '', '```', t2.to_string(), '```', ''])
    (out / 'summary.md').write_text(md)
    print(md)
    print('COMPANDER_DONE')


if __name__ == '__main__':
    main()
