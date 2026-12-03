#!/usr/bin/env python3
"""
Evaluation harness: score adapter checkpoints against ground-truth VST notes.

For every (piano, velocity, source note, target note) it renders the target with
each system and compares the result with the real VST recording of that note:

    codec_ceiling   ground-truth target -> codec encode/decode (DAC or SAME, from
                    the checkpoints' model.codec). The best any adapter working
                    in that latent space can sound. If this fails your bar,
                    the representation is the problem, not the adapter.
    resample        the source played faster/slower (a plain sampler). The
                    non-neural baseline the adapter has to beat.
    model:<name>    one entry per --checkpoint.

Inputs mirror training: the first --context seconds (4 s, as in
prepare_vst_piano.py) are peak-normalised to 0.95, DAC-encoded, and the latent is
cropped to --duration (default: the checkpoint's training crop; DAC 2 s = 172 frames,
SAME-L 4 s = 43). Every output is scaled back by the
inverse of its input gain, so `level_err_db` is the true loudness error vs the raw
WAV. All other metrics are level-matched first (see src/eval/metrics.py).

Outputs in --out-dir:
    per_item.csv    every metric for every item and system
    summary.md      tables by system, target register and interval size (also printed)
    summary.json    the same numbers, for diffing runs
    listen/         level-matched WAVs of a fixed note set, ground truth next to every system

Usage:
    # held-out-piano checkpoint (pianos read from its split manifest):
    python scripts/evaluate_adapter.py \
        --checkpoint checkpoints/dac_adapter_lopo_german_concert/best_model.pt

    # compare checkpoints on chosen pianos:
    python scripts/evaluate_adapter.py \
        --checkpoint checkpoints/dac_adapter/best_model.pt checkpoints/dac_adapter/checkpoint_epoch_49.pt \
        --pianos Jazz_Player_for_salmon --velocities 80

Multi-anchor mode (--anchors): simulates recording several notes of one piano
(e.g. --anchors 24 36 48 60 = C1 C2 C3 C4). Each target is rendered from the
recorded notes instead of one fixed source, and the interval tables become
"distance to the nearest anchor". Systems:
    resample@nearest        stretch the nearest anchor (a sampler with N samples)
    model@nearest:<name>    translate from the nearest anchor
    model@blend:<name>      between two anchors, translate from both and mix the
                            two same-pitch latents by inverse distance; outside
                            the anchor range this equals model@nearest
No retraining is involved. See docs/MULTI_ANCHOR_PLAN.md for the roadmap.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from tqdm import tqdm

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.eval.baselines import resample_pitch_shift
from src.eval.metrics import compare, level_match
from src.models.codecs import codec_name, load_codec
from src.models.dac_pitch_adapter import DACPitchAdapter

SR = 44100
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
REGISTERS = [('low 21-47', 21, 47), ('mid 48-71', 48, 71), ('high 72-108', 72, 108)]
INTERVALS = [('0', 0, 0), ('1-2', 1, 2), ('3-7', 3, 7), ('8-12', 8, 12), ('13-24', 13, 24), ('25+', 25, 200)]
HEADLINE = ['pitch_abs_cents', 'wrong_note', 'octave_error', 'mrstft', 'mrstft_audible', 'hf_ratio_err_db',
            'centroid_err_cents', 'envelope_err_db', 'decay_rate_err_db_s', 'sub_f0_excess_db',
            'interpartial_excess_db', 'subharmonic_excess_db', 'tail_interpartial_excess_db',
            'tail_flutter_excess_db', 'tail_spectral_err', 'wobble_excess_cents', 'level_err_db']


def midi_name(m):
    return f'{NOTE_NAMES[m % 12]}{m // 12 - 1}'


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def band(value, bands):
    for name, lo, hi in bands:
        if lo <= value <= hi:
            return name
    return '?'


def get_device(arg):
    if arg:
        return arg
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

class RawNotes:
    """Ground-truth VST WAVs: {raw_dir}/{piano}/{piano}_{Note}_{midi:03d}_v{vel:03d}.wav"""

    def __init__(self, raw_dir):
        self.raw_dir = Path(raw_dir)
        self._cache = {}

    def pianos(self):
        return sorted(p.name for p in self.raw_dir.iterdir() if p.is_dir())

    def get(self, piano, midi, vel):
        key = (piano, midi, vel)
        if key not in self._cache:
            hits = sorted((self.raw_dir / piano).glob(f'*_{midi:03d}_v{vel:03d}.wav'))
            if not hits:
                self._cache[key] = None
            else:
                x, sr = sf.read(str(hits[0]), always_2d=True)
                x = x.mean(axis=1)
                if sr != SR:
                    import librosa
                    x = librosa.resample(x, orig_sr=sr, target_sr=SR)
                self._cache[key] = x.astype(np.float64)
        return self._cache[key]


def fit(x, n):
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


# ---------------------------------------------------------------------------
# systems
# ---------------------------------------------------------------------------

class Codec:
    def __init__(self, dac, device, context_s, crop_frames):
        self.dac, self.device = dac, device        # a src/models/codecs.py codec
        self.context = int(context_s * SR)
        self.crop_frames = crop_frames

    @torch.no_grad()
    def encode(self, x):
        """Training-style input: first `context` s, peak-normalised -> (latent crop, gain)."""
        x = fit(x, self.context)
        peak = np.abs(x).max()
        gain = 0.95 / peak if peak > 0 else 1.0
        audio = torch.from_numpy(x * gain).float().view(1, 1, -1).to(self.device)
        z = self.dac.encode(audio)
        return z[:, :, :self.crop_frames], gain

    @torch.no_grad()
    def decode(self, z):
        return self.dac.decode(z)[:, 0].float().cpu().numpy().astype(np.float64)   # [B, N]


def checkpoint_config(path, fallback_cfg):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    return ckpt.get('config') or fallback_cfg


def load_adapter(path, dac, device, fallback_cfg):
    # load on CPU: the file also holds optimiser state (~2/3 of its size), which
    # must not land on the GPU when many checkpoints are scored at once
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ckpt.get('config') or fallback_cfg
    if codec_name(cfg) != dac.name:
        sys.exit(f'{path} was trained on codec {codec_name(cfg)}, but this run uses {dac.name}: '
                 f'score checkpoints of different codecs in separate runs')
    m = cfg['model']
    adapter = DACPitchAdapter(dac, inner_dim=m['inner_dim'], num_residual_blocks=m['num_residual_blocks'],
                              pitch_embed_dim=m['pitch_embed_dim'], dac_latent_dim=m['dac_latent_dim'],
                              dilations=m.get('dilations')).to(device)
    adapter.stripper.load_state_dict(ckpt['adapter_state_dict'])
    adapter.injector.load_state_dict(ckpt['injector_state_dict'])
    adapter.eval()
    epoch = ckpt.get('epoch', '?')
    del ckpt
    return adapter, cfg, epoch


def model_latents(adapter, z_src, src_midi, targets, device, batch_size):
    """Injector output latents [len(targets), latent_dim, T] for one source latent."""
    outs = []
    for i in range(0, len(targets), batch_size):
        chunk = targets[i:i + batch_size]
        B = len(chunk)
        with torch.no_grad():
            zt, _ = adapter.stripper(z_src.expand(B, -1, -1))
            s = torch.full((B,), src_midi, dtype=torch.long, device=device)
            tg = torch.tensor(chunk, dtype=torch.long, device=device)
            outs.append(adapter.injector(zt, s, tg))
    return torch.cat(outs)


def decode_batched(codec, z, batch_size):
    return np.concatenate([codec.decode(z[i:i + batch_size]) for i in range(0, len(z), batch_size)])


def nearest_anchor(t, anchors):
    return min(anchors, key=lambda a: (abs(t - a), a))


def bracket(t, anchors):
    """(lower, upper) anchors strictly around t, or None outside the anchor range / on an anchor."""
    lo = [a for a in anchors if a < t]
    hi = [a for a in anchors if a > t]
    if not lo or not hi or t in anchors:
        return None
    return max(lo), min(hi)


def train_pianos_of(cfg, all_pianos):
    """Which pianos the checkpoint was trained on (all of them, unless it used a split)."""
    split_file = (cfg.get('data') or {}).get('split_file')
    if split_file and (project_root / split_file).exists():
        split = json.loads((project_root / split_file).read_text())
        return set(split['train_pianos']), split
    return set(all_pianos), None


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def summarise(df):
    df = df.copy()
    df['pitch_abs_cents'] = df['pitch_offset_cents'].abs()
    df['wrong_note'] = (df['pitch_abs_cents'] > 50).astype(float)
    df.loc[df['pitch_offset_cents'].isna(), 'wrong_note'] = np.nan

    def table(by):
        g = df.groupby(by, sort=False)[HEADLINE]
        t = g.mean()
        t.insert(0, 'n', g.size())
        return t

    order = {name: i for i, (name, *_r) in enumerate(REGISTERS + INTERVALS)}
    by_sys = table(['system'])
    by_reg = table(['system', 'register']).sort_index(level=1, key=lambda s: s.map(order), sort_remaining=False)
    by_int = table(['system', 'interval']).sort_index(level=1, key=lambda s: s.map(order), sort_remaining=False)
    by_reg = by_reg.sort_index(level=0, sort_remaining=False)
    by_int = by_int.sort_index(level=0, sort_remaining=False)
    return by_sys, by_reg, by_int


def to_md(t):
    t = t.reset_index()
    cols = list(t.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, row in t.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append('-' if np.isnan(v) else (f'{v:.0%}' if c in ('wrong_note', 'octave_error') else f'{v:.2f}'))
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


LEGEND = """Metrics (mean; lower |value| is better). All but level_err_db are level-matched first.
- pitch_abs_cents: |tuning error| vs the real note.  wrong_note: share > 50 cents off.  octave_error: octave slip from the harmonic structure (sub-octave series, or odd partials gone; octave_error_pyin in per_item.csv is the old pYIN check).
- mrstft: multi-resolution STFT distance.  mrstft_audible: the same, ignoring bins > 60 dB below the reference peak.  hf_ratio_err_db: energy share above 4 kHz (negative = duller / low-pass blur).
- centroid_err_cents: brightness error.  envelope_err_db: attack/decay envelope error.
- decay_rate_err_db_s: decay slope error (positive = rings too long, e.g. buzz).  level_err_db: loudness vs the raw WAV.
- sub_f0_excess_db: extra energy below 0.8 x f0 (positive = spurious low tone / hum).
- interpartial_excess_db: broadband energy between the partials vs the real note (positive = hiss / roughness).  subharmonic_excess_db: a sub-octave tone midway between partials, beyond that noise (positive = growl).
- wobble_excess_cents: pitch warble (RMS cents, detrended, per-partial tracking) minus the real note's.
- tail_*: the decaying tail only, 1 s to the end (blank if under 0.5 s, or the real note has decayed into its noise floor). tail_interpartial_excess_db: hiss / grain between partials as the note dies away.  tail_flutter_excess_db: 6-40 Hz loudness wobble vs the real note, dB (frame-rate pumping, e.g. SAME-L's 10.8 Hz).  tail_spectral_err: log-spectral error with each frame judged against its own level.
codec_ceiling = codec round trip of the real target (the best an adapter in that latent space can do). resample = naive sampler stretch."""


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', nargs='*', default=[], help='Adapter checkpoint(s) to score')
    ap.add_argument('--config', default='config/dac_adapter_config.yaml',
                    help='Fallback model config if a checkpoint has none embedded')
    ap.add_argument('--raw-dir', default='data/raw/synthetic/piano')
    ap.add_argument('--pianos', nargs='*', default=None,
                    help="Default: the first checkpoint's held-out pianos, else all")
    ap.add_argument('--velocities', nargs='+', type=int, default=[80])
    ap.add_argument('--source-midis', nargs='+', type=int, default=[36, 48, 60, 72, 84])
    ap.add_argument('--anchors', nargs='*', type=int, default=None,
                    help='Multi-anchor mode: MIDI notes "recorded" from each piano (e.g. 24 36 48 60); '
                         'overrides --source-midis')
    ap.add_argument('--midi-low', type=int, default=21)
    ap.add_argument('--midi-high', type=int, default=108)
    ap.add_argument('--target-step', type=int, default=1, help='Evaluate every Nth target note')
    ap.add_argument('--listen-targets', nargs='*', type=int, default=[21, 36, 48, 60, 72, 84, 96, 108])
    ap.add_argument('--duration', type=float, default=None,
                    help="Scored window. Default: the first checkpoint's training crop (audio.duration), else 2.0")
    ap.add_argument('--context', type=float, default=4.0, help='Audio encoded before cropping')
    ap.add_argument('--score-window', type=float, default=None,
                    help='Score only the first N s of each output (default: the whole --duration crop). '
                         'Lets a model fed 4 s be compared with DAC models scored on 2 s')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--no-codec-ceiling', action='store_true')
    ap.add_argument('--no-resample', action='store_true')
    ap.add_argument('--out-dir', default=None, help='Default: output/eval/<timestamp>')
    ap.add_argument('--device', default=None)
    ap.add_argument('--codec', default=None, choices=['dac', 'same-l', 'same-s'],
                    help="Default: the first checkpoint's model.codec (dac if none)")
    return ap.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)
    out_dir = Path(args.out_dir or f'output/eval/{time.strftime("%Y%m%d_%H%M%S")}')
    (out_dir / 'listen').mkdir(parents=True, exist_ok=True)
    notes = RawNotes(project_root / args.raw_dir)
    all_pianos = notes.pianos()
    fallback_cfg = yaml.safe_load(open(project_root / args.config))

    first_cfg = checkpoint_config(args.checkpoint[0], fallback_cfg) if args.checkpoint else None
    cname = args.codec or (codec_name(first_cfg) if first_cfg else 'dac')
    if args.duration is None:
        args.duration = float((first_cfg or {}).get('audio', {}).get('duration', 2.0))
    print(f'Device {device} | loading codec {cname} ...')
    dac = load_codec(cname, device=device,
                     dac_model_type=fallback_cfg['model'].get('dac_model_type', '44khz'))
    crop_frames = int(args.duration * SR / dac.hop)
    n_samples = crop_frames * dac.hop
    n_score = min(n_samples, int(args.score_window * SR)) if args.score_window else n_samples
    codec = Codec(dac, device, args.context, crop_frames)

    models = []
    for path in args.checkpoint:
        adapter, cfg, epoch = load_adapter(path, dac, device, fallback_cfg)
        train_pianos, split = train_pianos_of(cfg, all_pianos)
        name = f'model:{Path(path).parent.name}/{Path(path).stem}'
        models.append((name, adapter, train_pianos))
        print(f'  {name} (epoch {epoch}) - trained on {"split " + split["name"] if split else "all pianos"}')

    pianos = args.pianos
    if not pianos:
        held = [p for p in all_pianos if models and p not in models[0][2]]
        pianos = held or all_pianos
    for name, _a, train_pianos in models:
        seen = [p for p in pianos if p in train_pianos]
        if seen:
            print(f'  NOTE: {name} was trained on {seen} - those rows measure seen pianos '
                  f'(column piano_in_train), not one-shot generalisation.')

    targets = list(range(args.midi_low, args.midi_high + 1, args.target_step))
    for t in args.listen_targets:
        if args.midi_low <= t <= args.midi_high and t not in targets:
            targets.append(t)
    targets.sort()

    anchor_mode = bool(args.anchors)
    if anchor_mode:
        anchors = sorted(set(args.anchors))
        jobs = [(p, v, anchors) for p in pianos for v in args.velocities]
        print(f'\nMulti-anchor mode: anchors {[midi_name(a) for a in anchors]}')
    else:
        jobs = [(p, v, [s]) for p in pianos for v in args.velocities for s in args.source_midis]
    sys_train = {name: tp for name, _a, tp in models}
    suffix = '@nearest' if anchor_mode else ''
    print(f'{len(jobs)} job(s) x {len(targets)} targets -> {out_dir}\n')

    rows = []
    gt_codec_cache = {}
    for piano, vel, srcs in tqdm(jobs, desc='jobs'):
        recs = {a: notes.get(piano, a, vel) for a in srcs}
        missing = [a for a, r in recs.items() if r is None]
        if missing:
            print(f'  missing source(s) {missing} for {piano} v{vel}, skipped')
            continue
        enc = {a: codec.encode(recs[a]) for a in srcs}          # anchor -> (latent, input gain)
        label = ('anchors' + '-'.join(str(a) for a in srcs)) if anchor_mode \
            else f'src{srcs[0]:03d}_{midi_name(srcs[0])}'
        listen_dir = out_dir / 'listen' / f'{piano}_v{vel:03d}_{label}'

        refs = {t: notes.get(piano, t, vel) for t in targets}
        valid = [t for t in targets if refs[t] is not None]
        refs = {t: fit(refs[t], n_samples) for t in valid}
        near = {t: nearest_anchor(t, srcs) for t in valid}
        brk = {t: bracket(t, srcs) for t in valid} if anchor_mode else {}

        outputs = {t: {} for t in valid}       # target -> system -> audio
        if not args.no_codec_ceiling:
            for t in valid:
                key = (piano, vel, t)
                if key not in gt_codec_cache:
                    z_t, g_t = codec.encode(notes.get(piano, t, vel))
                    gt_codec_cache[key] = fit(codec.decode(z_t)[0] / g_t, n_samples)
                outputs[t]['codec_ceiling'] = gt_codec_cache[key]
        if not args.no_resample:
            for t in valid:
                outputs[t]['resample' + suffix] = resample_pitch_shift(recs[near[t]], t - near[t], length=n_samples)
        for name, adapter, _tp in models:
            # latents each anchor has to produce: its nearest targets, plus both sides of a blend
            need = {a: sorted({t for t in valid if near[t] == a} |
                              {t for t in valid if brk.get(t) and a in brk[t]}) for a in srcs}
            lat = {}
            for a in srcs:
                if need[a]:
                    z = model_latents(adapter, enc[a][0], a, need[a], device, args.batch_size)
                    lat[a] = {t: z[i] for i, t in enumerate(need[a])}
            nname = name.replace('model:', f'model{suffix}:')
            audio = decode_batched(codec, torch.stack([lat[near[t]][t] for t in valid]), args.batch_size)
            for t, a in zip(valid, audio):
                outputs[t][nname] = fit(a / enc[near[t]][1], n_samples)
            if anchor_mode:
                bname = name.replace('model:', 'model@blend:')
                bt = [t for t in valid if brk[t]]
                if bt:
                    zs, inv_gain = [], []
                    for t in bt:
                        lo, hi = brk[t]
                        w = (hi - t) / (hi - lo)                       # weight of the lower anchor
                        zs.append(w * lat[lo][t] + (1 - w) * lat[hi][t])
                        inv_gain.append(w / enc[lo][1] + (1 - w) / enc[hi][1])
                    audio = decode_batched(codec, torch.stack(zs), args.batch_size)
                    for t, a, g in zip(bt, audio, inv_gain):
                        outputs[t][bname] = fit(a * g, n_samples)
                for t in valid:
                    if not brk[t]:
                        outputs[t][bname] = outputs[t][nname]

        for t in valid:
            ref, src_midi = refs[t], near[t]
            for system, pred in outputs[t].items():
                base = ('model:' + system.split(':', 1)[1]) if system.startswith('model') else None
                row = {'system': system, 'piano': piano, 'velocity': vel, 'src_midi': src_midi,
                       'tgt_midi': t, 'interval_st': t - src_midi,
                       'register': band(t, REGISTERS), 'interval': band(abs(t - src_midi), INTERVALS),
                       'piano_in_train': (piano in sys_train[base]) if base in sys_train else None}
                if anchor_mode:
                    row['anchors'] = '-'.join(str(a) for a in srcs)
                row.update(compare(pred[:n_score], ref[:n_score], SR, target_hz=midi_hz(t)))
                rows.append(row)
            if t in args.listen_targets:
                listen_dir.mkdir(parents=True, exist_ok=True)
                tag = f'tgt{t:03d}_{midi_name(t)}'
                sf.write(str(listen_dir / f'{tag}__gt.wav'), np.clip(ref, -1, 1), SR)
                for system, pred in outputs[t].items():
                    p = level_match(pred, ref)
                    peak = np.abs(p).max()
                    if peak > 0.99:
                        p = p * 0.99 / peak
                    safe = system.replace(':', '_').replace('/', '_').replace('@', '_')
                    sf.write(str(listen_dir / f'{tag}__{safe}.wav'), p, SR)

    if not rows:
        sys.exit('Nothing evaluated.')
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'per_item.csv', index=False)
    by_sys, by_reg, by_int = summarise(df)

    src_desc = f'anchors {args.anchors}' if anchor_mode else f'sources {args.source_midis}'
    int_title = ('## By distance to nearest anchor (semitones)' if anchor_mode
                 else '## By interval size (semitones)')
    md = [f'# Adapter evaluation  ({time.strftime("%Y-%m-%d %H:%M")})', '',
          f'Pianos: {", ".join(pianos)}  |  velocities {args.velocities}  |  {src_desc}  '
          f'|  targets {args.midi_low}-{args.midi_high} step {args.target_step}  |  window {args.duration}s (scored {n_score / SR:.2f}s)', '',
          LEGEND, '', '## By system', '', to_md(by_sys), '',
          '## By target register', '', to_md(by_reg), '',
          int_title, '', to_md(by_int), '']
    (out_dir / 'summary.md').write_text('\n'.join(md))
    (out_dir / 'summary.json').write_text(json.dumps({
        'args': vars(args),
        'by_system': json.loads(by_sys.to_json(orient='index')),
        'by_register': {f'{a} | {b}': v for (a, b), v in by_reg.to_dict(orient='index').items()},
        'by_interval': {f'{a} | {b}': v for (a, b), v in by_int.to_dict(orient='index').items()},
    }, indent=1, default=float))
    print('\n'.join(md))
    print(f'\nWrote {out_dir}/per_item.csv, summary.md, summary.json, listen/')


if __name__ == '__main__':
    main()
