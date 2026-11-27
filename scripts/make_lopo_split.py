#!/usr/bin/env python3
"""
Write a leave-one-piano-out (LOPO) split manifest for the DAC adapter.

The default split (scripts/prepare_vst_piano.py) holds out ~9 notes from every
(piano, velocity) group, so validation only asks "fill in a missing note of a
piano you've already heard". The product task is one note of an UNSEEN piano.
This manifest holds out whole piano types instead.

It doesn't move or copy any latents: it lists paths relative to the latent dir
(from both train/ and val/), so it is a small JSON file that you can commit and
that the cloud pipeline picks up with the code tarball.

Usage:
    python scripts/make_lopo_split.py --holdout German_Concert_for_salmon
    python scripts/train_dac_adapter.py --split config/splits/lopo_german_concert.json
    python scripts/evaluate_adapter.py \
        --checkpoint checkpoints/dac_adapter_lopo_german_concert/best_model.pt
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

project_root = Path(__file__).parent.parent


def piano_of(record):
    if 'piano_type' in record:
        return record['piano_type']
    return Path(record['file_path']).parent.name


def load_meta(path):
    try:
        d = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    except Exception:
        d = torch.load(path, map_location='cpu', weights_only=False)
    return piano_of(d), int(d['velocity']), int(d['midi_note'])


def default_name(holdout):
    short = [h.replace('_for_salmon', '').replace('__', '_').strip('_').lower() for h in holdout]
    return 'lopo_' + '+'.join(short)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--holdout', nargs='+', required=True, help='Piano type(s) to hold out')
    ap.add_argument('--latent-dir', default='data/vst_latents')
    ap.add_argument('--val-stride', type=int, default=3,
                    help='Keep every Nth note of each held-out group for in-training val '
                         '(val pairs grow as notes^2; the eval script uses all notes anyway)')
    ap.add_argument('--name', default=None)
    ap.add_argument('--out-dir', default='config/splits')
    args = ap.parse_args()

    latent_dir = Path(args.latent_dir)
    files = sorted(latent_dir.glob('train/sample_*.pt')) + sorted(latent_dir.glob('val/sample_*.pt'))
    if not files:
        sys.exit(f'No latents under {latent_dir}/{{train,val}}')

    print(f'Reading metadata of {len(files)} latents ...')
    groups = defaultdict(list)          # (piano, vel) -> [(midi, relpath)]
    for f in files:
        piano, vel, midi = load_meta(f)
        groups[(piano, vel)].append((midi, f.relative_to(latent_dir).as_posix()))

    pianos = sorted({p for p, _ in groups})
    unknown = [h for h in args.holdout if h not in pianos]
    if unknown:
        sys.exit(f'Unknown piano(s) {unknown}. Available: {pianos}')

    train, val = [], []
    for (piano, _vel), items in sorted(groups.items()):
        items.sort()
        if piano in args.holdout:
            val += [rel for i, (_m, rel) in enumerate(items) if i % args.val_stride == 0]
        else:
            train += [rel for _m, rel in items]

    name = args.name or default_name(args.holdout)
    manifest = {
        'name': name,
        'latent_dir': args.latent_dir,
        'holdout_pianos': sorted(args.holdout),
        'train_pianos': [p for p in pianos if p not in args.holdout],
        'val_stride': args.val_stride,
        'train': train,
        'val': val,
    }
    out = project_root / args.out_dir / f'{name}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + '\n')
    print(f'Holdout: {args.holdout}')
    print(f'Train:   {len(train)} latents from {len(manifest["train_pianos"])} pianos')
    print(f'Val:     {len(val)} latents (every note with index % {args.val_stride} == 0 in held-out groups)')
    print(f'Wrote    {out.relative_to(project_root)}')
    print(f'\nTrain:   python scripts/train_dac_adapter.py --split {out.relative_to(project_root)}')


if __name__ == '__main__':
    main()
