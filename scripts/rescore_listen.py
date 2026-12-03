#!/usr/bin/env python3
"""
Re-score the listen/ WAVs of an existing eval with the current metrics (no GPU).

evaluate_adapter.py saves, per source note, the real target (gt.wav) and every
system's output for a subset of targets. This recomputes compare() on those pairs,
so new metrics (e.g. interpartial_excess_db, the harmonic octave check) can be
read for old runs without re-generating any audio. It covers only the listen
subset (5 sources x 8 targets in the default eval), not all 440 pairs.

    python scripts/rescore_listen.py output/eval/same_exp5_4s [output/eval/quick_exp1_rescored ...]

Writes <eval dir>/listen_rescored.csv and prints medians per system and register.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.eval import metrics as M

COLS = ['mrstft_audible', 'interpartial_excess_db', 'subharmonic_excess_db', 'tail_interpartial_excess_db',
        'tail_flutter_excess_db', 'tail_spectral_err',
        'octave_error', 'octave_error_pyin', 'sub_f0_excess_db', 'wobble_excess_cents']


def load(p):
    x, sr = sf.read(str(p), always_2d=True)
    return x.mean(1), sr


def rescore(eval_dir):
    rows = []
    for d in sorted(p for p in (eval_dir / 'listen').iterdir() if p.is_dir() and 'src' in p.name):
        src = int(re.search(r'src(\d+)', d.name).group(1))
        for gt in sorted(d.glob('*__gt.wav')):
            tag = gt.name[:-len('__gt.wav')]
            tgt = int(re.search(r'tgt(\d+)', tag).group(1))
            ref, sr = load(gt)
            for w in sorted(d.glob(f'{tag}__*.wav')):
                system = w.name[len(tag) + 2:-4]
                if system == 'gt':
                    continue
                pred, _ = load(w)
                m = M.compare(pred, ref, sr, target_hz=440.0 * 2 ** ((tgt - 69) / 12))
                rows.append(dict(eval=eval_dir.name, system=system, src_midi=src, tgt_midi=tgt, **m))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('eval_dirs', nargs='+')
    args = ap.parse_args()
    for e in map(Path, args.eval_dirs):
        df = rescore(e)
        df.to_csv(e / 'listen_rescored.csv', index=False)
        df['register'] = pd.cut(df.tgt_midi, [20, 47, 71, 108], labels=['low 21-47', 'mid 48-71', 'high 72-108'])
        pd.set_option('display.width', 200)
        print(f'\n## {e.name}: {len(df)} pairs, medians (octave columns: share)\n')
        agg = {c: ('mean' if c.startswith('octave') else 'median') for c in COLS}
        print(df.groupby('system')[COLS].agg(agg).round(2).to_string())
        print()
        print(df.groupby(['system', 'register'], observed=True)[COLS[:5]].median().round(1).unstack().to_string())


if __name__ == '__main__':
    main()
