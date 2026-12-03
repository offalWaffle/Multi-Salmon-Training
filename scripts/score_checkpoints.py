#!/usr/bin/env python3
"""
Quick audio-domain scan of every checkpoint in a run, to pick the one that
sounds best instead of the one with the lowest latent val loss.

The latent val loss is blind to audible faults: on the German Concert held-out
run it improved steadily while some sources grew a loud ~98 Hz hum (see
docs/EVAL_HARNESS_SPEC.md §10). This scores each checkpoint in the audio domain
on a small grid and ranks them.

Protocol (one checkpoint at a time, so memory stays flat):
    pianos   the run's held-out pianos (from its split manifest), else --pianos
    sources  C2 C4 C6 (36 60 84), velocity 80
    targets  every 3rd key, A0..C8; identity items (src == tgt) excluded
    systems  models only (no codec ceiling / resample)

Ranking: mean MR-STFT, after removing checkpoints whose worst source is more
than --max-src-gap worse than their mean: that catches a failure limited to
some input notes (on the German Concert run, C4 at epoch >= 69: worst 1.08 vs
mean 0.87, while epoch 59 had 0.85 vs 0.82). hum_share / sub_f0_db are shown for
information only: healthy outputs already carry +7-9 dB of low-end excess in the
bass/mid, so an absolute hum threshold doesn't separate the failure.

Usage:
    python scripts/score_checkpoints.py checkpoints/dac_adapter_lopo_german_concert
    python scripts/score_checkpoints.py RUN_DIR_A RUN_DIR_B      # compare runs

Writes output/eval/scan_<run names>/: per_item.csv (from evaluate_adapter.py),
ranking.md, selection.json. Pass the chosen checkpoint to evaluate_adapter.py
for the full report.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

project_root = Path(__file__).parent.parent


def checkpoints_in(run_dir):
    run_dir = Path(run_dir)
    pts = sorted(run_dir.glob('*.pt'))
    if not pts:
        sys.exit(f'No .pt files in {run_dir}')

    def key(p):
        m = re.search(r'epoch_(\d+)', p.stem)
        if m:
            return (0, int(m.group(1)), '')
        m = re.search(r'step_(\d+)', p.stem)
        return (1, int(m.group(1)), '') if m else (2, 0, p.stem)
    return sorted(pts, key=key)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dirs', nargs='+', help='Checkpoint directories to scan')
    ap.add_argument('--pianos', nargs='*', default=None)
    ap.add_argument('--source-midis', nargs='+', type=int, default=[36, 60, 84])
    ap.add_argument('--target-step', type=int, default=3)
    ap.add_argument('--hum-db', type=float, default=10.0,
                    help='sub_f0_excess_db above this counts as a hum (hum_share column; informational)')
    ap.add_argument('--max-src-gap', type=float, default=0.15,
                    help='Not selected if worst-source audible MR-STFT exceeds the mean by more than this')
    ap.add_argument('--rank-by', default='mrstft_aud',
                    help='Ranking column, e.g. tail_spec (lower is better). Default: mrstft_aud')
    ap.add_argument('--max-aud-loss', type=float, default=0.02,
                    help='With --rank-by other than mrstft_aud: only checkpoints within this of the '
                         'best mrstft_aud are eligible, so the attack does not get worse')
    ap.add_argument('--batch-size', type=int, default=4, help='Decode batch (memory)')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    ckpts = [p for d in args.run_dirs for p in checkpoints_in(d)]
    names = '+'.join(Path(d).name for d in args.run_dirs)
    out_dir = Path(args.out_dir or f'output/eval/scan_{names}')

    # One checkpoint per evaluate_adapter.py call: only one adapter is in memory
    # at a time (each is ~110 MB of weights plus decode buffers), so a 12-checkpoint
    # scan fits on a 16 GB Mac. Parts are kept, so a rerun skips finished ones.
    print(f'Scoring {len(ckpts)} checkpoint(s) -> {out_dir}')
    parts = []
    for i, ck in enumerate(ckpts, 1):
        part = out_dir / 'parts' / f'{ck.parent.name}__{ck.stem}'
        if not (part / 'per_item.csv').exists():
            cmd = [sys.executable, str(project_root / 'scripts/evaluate_adapter.py'),
                   '--checkpoint', str(ck),
                   '--source-midis', *map(str, args.source_midis),
                   '--target-step', str(args.target_step),
                   '--batch-size', str(args.batch_size),
                   '--no-codec-ceiling', '--no-resample', '--listen-targets',
                   '--out-dir', str(part)]
            if args.pianos:
                cmd += ['--pianos', *args.pianos]
            if args.device:
                cmd += ['--device', args.device]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f'  [{i}/{len(ckpts)}] {ck}')
        parts.append(pd.read_csv(part / 'per_item.csv'))
    pd.concat(parts).to_csv(out_dir / 'per_item.csv', index=False)

    df = pd.read_csv(out_dir / 'per_item.csv')
    df = df[df['interval_st'] != 0].copy()
    df['hum'] = (df['sub_f0_excess_db'] > args.hum_db).astype(float)

    # Rank by the audible-floor MR-STFT: plain mrstft counts errors 60-100 dB
    # down (the decay noise floor), which SAME-L removes and DAC adds. Part
    # files from before the column existed fall back to plain mrstft.
    if 'mrstft_audible' not in df:
        df['mrstft_audible'] = df['mrstft']
    by_src = df.groupby(['system', 'src_midi'])['mrstft_audible'].mean().unstack()
    t = df.groupby('system').agg(
        mrstft_aud=('mrstft_audible', 'mean'),
        mrstft=('mrstft', 'mean'),
        hum_share=('hum', 'mean'),
        sub_f0_db=('sub_f0_excess_db', 'mean'),
        octave_err=('octave_error', 'mean'),
        hf_ratio_db=('hf_ratio_err_db', 'mean'),
        centroid_cents=('centroid_err_cents', 'mean'),
        envelope_db=('envelope_err_db', 'mean'),
        decay_db_s=('decay_rate_err_db_s', 'mean'),
        wobble_c=('wobble_excess_cents', 'median'),
    )
    # newer metrics; part files from older evals don't have them
    for col, src in (('interpart_db', 'interpartial_excess_db'), ('subharm_db', 'subharmonic_excess_db'),
                     ('tail_ip_db', 'tail_interpartial_excess_db'), ('tail_flut_db', 'tail_flutter_excess_db'),
                     ('tail_spec', 'tail_spectral_err')):
        if src in df:
            t[col] = df.groupby('system')[src].median()
    t.insert(1, 'worst_src_aud', by_src.max(axis=1))
    t.insert(2, 'worst_src', by_src.idxmax(axis=1))

    epochs, val = {}, {}
    for p in ckpts:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        key = f'model:{p.parent.name}/{p.stem}'
        epochs[key], val[key] = ck.get('epoch'), ck.get('best_val_loss')
    t.insert(0, 'epoch', [epochs.get(s) for s in t.index])
    if args.rank_by not in t:
        sys.exit(f'--rank-by {args.rank_by}: no such column ({", ".join(t.columns)})')
    t = t.sort_values(args.rank_by)

    ok = t[t['worst_src_aud'] - t['mrstft_aud'] <= args.max_src_gap]
    if args.rank_by != 'mrstft_aud':
        ok = ok[ok['mrstft_aud'] <= t['mrstft_aud'].min() + args.max_aud_loss]
    pick = (ok if len(ok) else t).index[0]
    path = next(p for p in ckpts if f'model:{p.parent.name}/{p.stem}' == pick)

    lines = ['| checkpoint | ' + ' | '.join(t.columns) + ' |', '|' + '---|' * (len(t.columns) + 1)]
    for s, row in t.iterrows():
        cells = []
        for c in t.columns:
            v = row[c]
            if c in ('hum_share', 'octave_err'):
                cells.append(f'{v:.0%}')
            elif c in ('epoch', 'worst_src'):
                cells.append(str(int(v)) if pd.notna(v) else '-')
            else:
                cells.append(f'{v:.2f}')
        mark = ' **<- selected**' if s == pick else ''
        lines.append(f'| {s.replace("model:", "")}{mark} | ' + ' | '.join(cells) + ' |')
    md = '\n'.join([
        f'# Checkpoint scan: {names}', '',
        f'Sources {args.source_midis}, every {args.target_step} keys, identity items excluded. '
        + (f'Sorted by {args.rank_by}; eligible: mrstft_aud within {args.max_aud_loss} of the best. '
           if args.rank_by != 'mrstft_aud' else '') +
        f'mrstft_aud = mean audible MR-STFT (bins > 60 dB below the reference peak ignored; plain mrstft alongside). hum_share = items with sub_f0_excess_db > {args.hum_db} dB '
        f'(informational). wobble_c = median pitch-warble excess over the real note, cents. interpart_db / subharm_db = median noise between partials / sub-octave tone vs the real note, dB. tail_ip_db / tail_flut_db / tail_spec = the same noise, 6-40 Hz loudness flutter (dB) and per-frame spectral error over the tail (1 s to the end of the scored window: 1-3.95 s for 4 s SAME-L runs, 1-1.95 s for 2 s DAC runs). Not selected: worst source > mean + {args.max_src_gap}.', '',
        *lines, '', f'Selected: `{path}`', ''])
    (out_dir / 'ranking.md').write_text(md)
    (out_dir / 'selection.json').write_text(json.dumps({
        'selected': str(path), 'system': pick,
        'ranking': json.loads(t.to_json(orient='index')),
    }, indent=1))
    print(md)


if __name__ == '__main__':
    main()
