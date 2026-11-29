"""
Objective audio metrics: compare a generated note with the ground-truth note.

All functions take mono float numpy arrays at sample rate `sr`. Except for
`level_error_db`, every metric in `compare()` is computed after RMS-matching the
prediction to the reference, so it measures shape/timbre rather than loudness.

Metric guide (lower |value| is better for all):
    pitch_offset_cents   fine tuning error vs the reference, from cross-correlating
                         log-frequency spectra (robust to inharmonicity because the
                         stretched partials of the reference are matched as a whole)
    octave_error         pYIN median f0 differs from the reference by > 600 cents
                         (catches octave slips the ±600-cent correlation can't see)
    mrstft               multi-resolution STFT distance (spectral convergence +
                         log-magnitude L1), the same family as the training STFT loss
    hf_ratio_err_db      error in the share of energy above 4 kHz - the "low-pass
                         blur" detector (negative = duller than the reference)
    centroid_err_cents   error in energy-weighted spectral centroid (brightness)
    envelope_err_db      mean |dB| error of the frame-RMS envelope (attack/decay shape)
    decay_rate_err_db_s  error in the fitted decay slope; positive = rings longer
                         than the reference (a stationary "buzz" shows up here)
    level_err_db         raw RMS loudness error, before level matching
    sub_f0_excess_db     extra energy below 0.8 x f0 vs the reference (positive =
                         spurious low tone / hum; needs target_hz)
"""

import numpy as np
from scipy.signal import resample_poly

EPS = 1e-10


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _frames(x, n, hop):
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    count = 1 + (len(x) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    return x[idx]


def _stft_mag(x, n_fft, hop):
    win = np.hanning(n_fft)
    return np.abs(np.fft.rfft(_frames(x, n_fft, hop) * win, axis=1))   # [frames, bins]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + EPS))


def level_match(pred, ref):
    """Scale `pred` so its RMS equals `ref`'s."""
    return pred * (rms(ref) / rms(pred))


def frame_db(x, frame=2048, hop=512):
    f = _frames(x, frame, hop)
    return 10.0 * np.log10(np.mean(f ** 2, axis=1) + EPS)


def _align(pred, ref):
    n = min(len(pred), len(ref))
    return np.asarray(pred[:n], dtype=np.float64), np.asarray(ref[:n], dtype=np.float64)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def level_error_db(pred, ref):
    return 20.0 * np.log10(rms(pred) / rms(ref))


def pitch_offset_cents(pred, ref, sr, max_cents=600.0, res_cents=5.0,
                       fmin=25.0, fmax=20000.0, analysis_s=1.5, n_fft=16384):
    """Pitch of `pred` relative to `ref`, in cents (positive = pred is sharp)."""
    n = int(analysis_s * sr)
    if rms(pred[:n]) < 1e-5 or rms(ref[:n]) < 1e-5:
        return float('nan')
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    grid = fmin * 2.0 ** (np.arange(0.0, 1200.0 * np.log2(fmax / fmin), res_cents) / 1200.0)

    def logspec(x):
        mag = _stft_mag(x[:n], n_fft, n_fft // 4).mean(axis=0)
        g = np.interp(grid, freqs, mag)
        g = np.log(g + 1e-3 * g.max() + EPS)          # 60 dB dynamic-range floor
        g = g - g.mean()
        return g / (g.std() + EPS)

    a, b = logspec(pred), logspec(ref)
    L = int(round(max_cents / res_cents))
    lags = np.arange(-L, L + 1)
    # score[l] = mean_i a[i + l] * b[i]
    scores = np.array([
        np.mean(a[max(0, l):len(a) + min(0, l)] * b[max(0, -l):len(b) - max(0, l)])
        for l in lags
    ])
    k = int(np.argmax(scores))
    delta = 0.0
    if 0 < k < len(scores) - 1:
        denom = scores[k - 1] - 2 * scores[k] + scores[k + 1]
        if abs(denom) > EPS:
            delta = 0.5 * (scores[k - 1] - scores[k + 1]) / denom
    return float((lags[k] + delta) * res_cents)


def f0_median_hz(x, sr, expected_hz, analysis_s=1.0):
    """Median pYIN f0 over the first `analysis_s`, searched ±~1 octave around expected."""
    import librosa
    sr_lo = 16000
    y = resample_poly(np.asarray(x[:int(analysis_s * sr)], dtype=np.float64), 160, 441) \
        if sr == 44100 else librosa.resample(x[:int(analysis_s * sr)], orig_sr=sr, target_sr=sr_lo)
    if rms(y) < 1e-5:
        return float('nan')
    fmin = max(25.0, expected_hz / 2.2)
    fmax = min(7000.0, expected_hz * 2.2)
    frame = 4096 if fmin < 60 else 2048
    f0, voiced, _ = librosa.pyin(y.astype(np.float32), fmin=fmin, fmax=fmax, sr=sr_lo,
                                 frame_length=frame, hop_length=256)
    f0 = f0[voiced & np.isfinite(f0)]
    return float(np.median(f0)) if len(f0) else float('nan')


def mrstft_distance(pred, ref, fft_sizes=(512, 1024, 2048, 4096)):
    total = 0.0
    for n in fft_sizes:
        P, R = _stft_mag(pred, n, n // 4), _stft_mag(ref, n, n // 4)
        sc = np.linalg.norm(R - P) / (np.linalg.norm(R) + EPS)
        floor = 1e-5 * R.max() + EPS                    # ignore sub-(-100 dB) noise bins
        lm = np.mean(np.abs(np.log(P + floor) - np.log(R + floor)))
        total += sc + lm
    return float(total / len(fft_sizes))


def hf_ratio_err_db(pred, ref, sr, cutoff_hz=4000.0, n_fft=2048):
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    hi = freqs >= cutoff_hz

    def ratio_db(x):
        p = (_stft_mag(x, n_fft, n_fft // 4) ** 2).mean(axis=0)
        return 10.0 * np.log10(p[hi].sum() / (p.sum() + EPS) + EPS)

    return float(ratio_db(pred) - ratio_db(ref))


def spectral_centroid_hz(x, sr, n_fft=2048, hop=512):
    P = _stft_mag(x, n_fft, hop) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    energy = P.sum(axis=1)
    keep = energy > energy.max() * 1e-5
    cent = (P[keep] * freqs).sum(axis=1) / (energy[keep] + EPS)
    return float(np.sum(cent * energy[keep]) / (energy[keep].sum() + EPS))


def centroid_err_cents(pred, ref, sr):
    return float(1200.0 * np.log2(spectral_centroid_hz(pred, sr) / spectral_centroid_hz(ref, sr)))


def envelope_err_db(pred, ref, range_db=60.0):
    rd, pd = frame_db(ref), frame_db(pred)
    k = min(len(rd), len(pd))
    rd, pd = rd[:k], pd[:k]
    floor = rd.max() - 80.0
    rd, pd = np.maximum(rd, floor), np.maximum(pd, floor)
    mask = rd > rd.max() - range_db
    return float(np.mean(np.abs(pd[mask] - rd[mask])))


def decay_rate_db_per_s(x, sr, hop=512, skip_s=0.1, range_db=60.0):
    env = frame_db(x, hop=hop)
    t = np.arange(len(env)) * hop / sr
    pk = int(np.argmax(env))
    start = pk + int(skip_s * sr / hop)
    seg, ts = env[start:], t[start:]
    m = seg > env[pk] - range_db
    if m.sum() < 5:
        return float('nan')
    return float(np.polyfit(ts[m], seg[m], 1)[0])


def sub_f0_excess_db(pred, ref, sr, f0_hz, n_fft=8192, fmin=20.0, analysis_s=1.5):
    """Excess energy below the fundamental: (pred share - ref share) in dB.

    A real note has almost nothing below 0.8 x f0, so a large positive value
    means a spurious low tone or rumble (e.g. a learned hum that pYIN reads as
    an octave error). Shares are of each signal's own total energy.
    """
    n = int(analysis_s * sr)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    lo = (freqs >= fmin) & (freqs < 0.8 * f0_hz)
    if not lo.any():
        return float('nan')

    def share_db(x):
        p = (_stft_mag(x[:n], n_fft, n_fft // 4) ** 2).mean(axis=0)
        return 10.0 * np.log10(p[lo].sum() / (p.sum() + EPS) + 1e-7)   # -70 dB floor

    return float(share_db(pred) - share_db(ref))


def compare(pred, ref, sr, target_hz=None):
    """All metrics for one (prediction, reference) pair."""
    pred, ref = _align(pred, ref)
    out = {'level_err_db': level_error_db(pred, ref)}
    p = level_match(pred, ref)
    out['pitch_offset_cents'] = pitch_offset_cents(p, ref, sr)
    out['mrstft'] = mrstft_distance(p, ref)
    out['hf_ratio_err_db'] = hf_ratio_err_db(p, ref, sr)
    out['centroid_err_cents'] = centroid_err_cents(p, ref, sr)
    out['envelope_err_db'] = envelope_err_db(p, ref)
    out['decay_rate_err_db_s'] = decay_rate_db_per_s(p, sr) - decay_rate_db_per_s(ref, sr)
    if target_hz is not None:
        out['sub_f0_excess_db'] = sub_f0_excess_db(p, ref, sr, target_hz)
        fp, fr = f0_median_hz(p, sr, target_hz), f0_median_hz(ref, sr, target_hz)
        out['f0_pred_hz'], out['f0_ref_hz'] = fp, fr
        both = np.isfinite(fp) and np.isfinite(fr)
        pyin_cents = 1200.0 * np.log2(fp / fr) if both else float('nan')
        out['octave_error'] = float(abs(pyin_cents) > 600.0) if both else float('nan')
        # High notes keep only a few partials below Nyquist, so the spectral
        # cross-correlation can lock partial k onto k+1 (e.g. 5:4 = 386 cents).
        # pYIN is coarser (10-cent bins) but can't make that mistake: if the two
        # disagree by > 100 cents, trust pYIN.
        out['pitch_source'] = 'xcorr'
        if both and abs(pyin_cents) <= 600.0 and abs(out['pitch_offset_cents'] - pyin_cents) > 100.0:
            out['pitch_offset_cents'] = float(pyin_cents)
            out['pitch_source'] = 'pyin'
    return out
