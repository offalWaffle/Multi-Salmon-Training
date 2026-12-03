"""
Objective audio metrics: compare a generated note with the ground-truth note.

All functions take mono float numpy arrays at sample rate `sr`. Except for
`level_error_db`, every metric in `compare()` is computed after RMS-matching the
prediction to the reference, so it measures shape/timbre rather than loudness.

Metric guide (lower |value| is better for all):
    pitch_offset_cents   fine tuning error vs the reference, from cross-correlating
                         log-frequency spectra (robust to inharmonicity because the
                         stretched partials of the reference are matched as a whole)
    octave_error         octave slip from the harmonic structure (needs target_hz):
                         down = a sub-octave series (energy midway between partials)
                         within 10 dB of the partials, > 10 dB above the reference's
                         and 6 dB over the broadband level; up = the odd partials
                         > 15 dB under the even ones and > 15 dB weaker relative to
                         them than in the reference (needs >= 4 partials below
                         16 kHz). Full sample rate, so unlike
                         pYIN it works at the top of the keyboard
    octave_error_pyin    the old check: pYIN median f0 > 600 cents from the
                         reference's. Unreliable above ~note 100 (16 kHz analysis)
                         and on notes with weak odd partials (e.g. G1/G#1)
    interpartial_excess_db  energy at the 1/4 and 3/4 points between partials vs
                         the partials, pred minus ref: broadband noise / smear
                         between partials (hiss, roughness). Positive = noisier
    subharmonic_excess_db   energy midway between partials minus that at the 1/4
                         points, pred minus ref: a sub-octave TONE (f0/2 series)
                         beyond the broadband noise. Positive = growl / octave-down
    mrstft               multi-resolution STFT distance (spectral convergence +
                         log-magnitude L1), the same family as the training STFT loss
    mrstft_audible       the same with the log-magnitude floor at -60 dB re the
                         reference's peak bin instead of -100 dB, so errors in bins
                         nobody can hear (decay noise floor, ultrasonic hiss) don't
                         count. Compares codecs fairly: SAME-L cleans the noise floor,
                         which plain mrstft scores as a large error
    hf_ratio_err_db      error in the share of energy above 4 kHz - the "low-pass
                         blur" detector (negative = duller than the reference)
    centroid_err_cents   error in energy-weighted spectral centroid (brightness)
    envelope_err_db      mean |dB| error of the frame-RMS envelope (attack/decay shape)
    decay_rate_err_db_s  error in the fitted decay slope; positive = rings longer
                         than the reference (a stationary "buzz" shows up here)
    level_err_db         raw RMS loudness error, before level matching
    sub_f0_excess_db     extra energy below 0.8 x f0 vs the reference (positive =
                         spurious low tone / hum; needs target_hz)
    pitch_wobble_cents   RMS frame-by-frame pitch deviation after a linear detrend,
                         from per-partial peak tracking (warble / wow; needs target_hz)
    wobble_excess_cents  pitch_wobble_cents of pred minus that of the reference
                         (real strings beat a little, so ~1 cent is normal)

Tail metrics (from TAIL_START_S = 1 s to the end; NaN if under 0.5 s of tail, or if
the reference's tail is down in its noise floor, > 60 dB under its peak frame). The
whole-note metrics above are dominated by the attack, and the -60 dB floor of
mrstft_audible hides most of a decay, so faults that only appear as the note dies
away need their own window:
    tail_interpartial_excess_db  interpartial_excess_db over the tail (hiss / grain
                         filling in between the partials as the note decays)
    tail_flutter_excess_db   loudness wobble at 6-40 Hz in the tail (detrended dB
                         envelope, RMS), pred minus ref, dB. Catches frame-rate
                         pumping, e.g. SAME-L's 10.8 Hz latent frames. Slow string
                         beating (< 6 Hz) is excluded
    tail_spectral_err    log-spectral error in the tail with a per-FRAME floor (bins
                         > 50 dB under that frame's peak ignored), so quiet tail frames
                         are judged against their own level, not the attack's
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


def mrstft_distance(pred, ref, fft_sizes=(512, 1024, 2048, 4096), floor_db=100.0):
    """Spectral convergence + log-magnitude L1, averaged over resolutions.

    Bins below `floor_db` under the reference's loudest bin are lifted to that
    floor in both signals, so differences down there don't count.
    """
    total = 0.0
    for n in fft_sizes:
        P, R = _stft_mag(pred, n, n // 4), _stft_mag(ref, n, n // 4)
        sc = np.linalg.norm(R - P) / (np.linalg.norm(R) + EPS)
        floor = 10 ** (-floor_db / 20) * R.max() + EPS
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


def pitch_track_cents(x, sr, f0_hz, start_s=0.1, end_s=1.5, max_partials=12,
                      fmax=6000.0, floor_db=40.0):
    """Frame-by-frame pitch deviation (cents, around the note's own median).

    Tracks each harmonic partial separately (piano partials are stretched, so
    they are located in the time-averaged spectrum, not assumed at k x f0),
    refines its frequency per frame by parabolic interpolation of the log
    magnitude, converts to cents around that partial's median, then averages
    the partials per frame weighted by power. Much finer than pYIN (10-cent
    bins), so it sees the few-cent warble that a median pitch hides.

    The FFT size scales with the note (>= 6 bins between partials): long for
    the bass, short in the treble, so fast wobble isn't smoothed away.
    Returns (track_cents [frames], hop_s); empty track if no stable partial.
    """
    n_fft = int(np.clip(2 ** np.ceil(np.log2(6 * sr / f0_hz)), 2048, 8192))
    hop = 256
    seg = np.asarray(x[int(start_s * sr):int(end_s * sr)], dtype=np.float64)
    if len(seg) < n_fft + 4 * hop:
        return np.zeros(0), hop / sr
    S = _stft_mag(seg, n_fft, hop)                                  # [frames, bins]
    L = np.log(S + EPS)
    P = S ** 2
    avg = P.mean(axis=0)
    binhz = sr / n_fft
    peaks = []
    for k in range(1, max_partials + 1):
        fk = k * f0_hz
        if fk > min(fmax, 0.45 * sr):
            break
        half = min(0.03, 0.4 / k) * fk                               # stay clear of k±1
        lo, hi = int((fk - half) / binhz), int(np.ceil((fk + half) / binhz))
        lo, hi = max(lo, 2), min(hi, len(avg) - 3)
        if hi <= lo:
            continue
        peaks.append(lo + int(np.argmax(avg[lo:hi + 1])))
    if not peaks:
        return np.zeros(0), hop / sr
    strongest = max(avg[b] for b in peaks)
    peaks = [b for b in peaks if 10 * np.log10(avg[b] / strongest + EPS) > -floor_db]

    devs, wts = [], []
    for b in peaks:
        win = np.arange(b - 2, b + 3)                               # +-2 bins around the partial
        k = win[np.argmax(L[:, win], axis=1)]                       # per-frame peak bin
        k = np.clip(k, 1, L.shape[1] - 2)
        r = np.arange(L.shape[0])
        a, m, c = L[r, k - 1], L[r, k], L[r, k + 1]
        den = a - 2 * m + c
        d = np.where(np.abs(den) > EPS, 0.5 * (a - c) / np.where(np.abs(den) > EPS, den, 1), 0.0)
        f = (k + np.clip(d, -0.5, 0.5)) * binhz
        cents = 1200 * np.log2(f / np.median(f))
        devs.append(cents)
        wts.append(P[r, k])
    devs, wts = np.array(devs), np.array(wts)                       # [partials, frames]
    frame_pow = wts.sum(axis=0)
    keep = 10 * np.log10(frame_pow / (frame_pow.max() + EPS) + EPS) > -floor_db
    track = (devs * wts).sum(axis=0) / (frame_pow + EPS)
    return track[keep], hop / sr


def pitch_wobble_cents(x, sr, f0_hz, **kw):
    """RMS pitch deviation (cents) after removing a linear trend.

    The trend removal keeps the slow, natural pitch fall of a decaying string
    out of it, so what's left is warble / wow / jitter. nan if untrackable.
    """
    track, _ = pitch_track_cents(x, sr, f0_hz, **kw)
    if len(track) < 8:
        return float('nan')
    t = np.arange(len(track))
    resid = track - np.polyval(np.polyfit(t, track, 1), t)
    return float(np.sqrt(np.mean(resid ** 2)))


# ---------------------------------------------------------------------------
# harmonic structure: energy between partials, octave check
# ---------------------------------------------------------------------------

def harmonic_structure(x, sr, f0_hz, start_s=0.05, end_s=1.0, fmax=16000.0, max_partials=10):
    """Energy between the partials, relative to the partials, over start_s..end_s.

    Partials are located as the spectral peak near k x f0 (searching +-0.25 f0 around
    the last one found + f0, so piano inharmonicity is followed). Between each pair
    of neighbours (and between 0 Hz and partial 1) it reads the peak power at the
    midpoint ("half", where a sub-octave series f0/2, 3f0/2, ... sits) and at the
    1/4 and 3/4 points ("quarter", broadband noise / smear only). Returns dB:
        half_db, quarter_db  between-partial power vs partial power (sums)
        odd_even_db          odd vs even partials (very low = sounds an octave up)
        n_partials           partials used (below fmax)
    """
    from scipy.signal import get_window
    nan = dict(half_db=np.nan, quarter_db=np.nan, odd_even_db=np.nan, n_partials=0)
    # Blackman-Harris (-92 dB sidelobes): a Hann window leaks enough partial energy
    # into the 1/4 points of low notes to hide a -70 dB noise floor. Low notes need
    # a long FFT to resolve f0/4 spacing; they also ring long enough to fill it.
    n_fft = 65536 if f0_hz < 40 else 32768 if f0_hz < 120 else 16384
    end_s = max(end_s, start_s + n_fft / sr)
    seg = np.asarray(x[int(start_s * sr):int(end_s * sr)], dtype=np.float64)
    K = int(min(max_partials, fmax / f0_hz))
    if K < 1 or rms(seg) < 1e-5:
        return nan
    win = get_window('blackmanharris', n_fft)
    P = (np.abs(np.fft.rfft(_frames(seg, n_fft, n_fft // 4) * win, axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bin_hz = sr / n_fft

    def peak_near(f, half_width):
        m = np.abs(freqs - f) <= max(half_width, 4 * bin_hz)   # BH main lobe: +-4 bins
        return (P[m].max(), freqs[m][np.argmax(P[m])]) if m.any() else (0.0, f)

    partials, pos, prev = [], [], 0.0
    for _ in range(K):
        p, f = peak_near(prev + f0_hz, 0.25 * f0_hz)
        partials.append(p); pos.append(f); prev = f
    edges = [0.0] + pos
    w = 0.05 * f0_hz
    half = sum(peak_near(0.5 * (a + b), w)[0] for a, b in zip(edges[:-1], edges[1:]))
    quarter = 0.5 * sum(peak_near(a + q * (b - a), w)[0]
                        for a, b in zip(edges[:-1], edges[1:]) for q in (0.25, 0.75))
    H = np.array(partials)
    db = lambda v: 10.0 * np.log10(v + EPS ** 2)
    return dict(half_db=db(half) - db(H.sum()), quarter_db=db(quarter) - db(H.sum()),
                odd_even_db=db(H[0::2].sum()) - db(H[1::2].sum()) if K >= 2 else np.nan,
                n_partials=K)


def harmonic_metrics(pred, ref, sr, f0_hz):
    """Between-partial and octave metrics of pred vs ref (see compare())."""
    hp, hr = harmonic_structure(pred, sr, f0_hz), harmonic_structure(ref, sr, f0_hz)
    out = {'interpartial_excess_db': hp['quarter_db'] - hr['quarter_db'],
           'subharmonic_excess_db': (hp['half_db'] - hp['quarter_db']) - (hr['half_db'] - hr['quarter_db'])}
    if not (np.isfinite(hp['half_db']) and np.isfinite(hr['half_db'])):
        out['octave_error'] = np.nan
        return out
    # down: a sub-octave series about as strong as the partials, where the real note
    # has none, and a TONE (midpoints 6 dB over the 1/4 points), not broadband noise
    down = (hp['half_db'] > -10.0 and hp['half_db'] - hr['half_db'] > 10.0
            and hp['half_db'] - hp['quarter_db'] > 6.0)
    # up: the odd partials collapse to near nothing (needs >= 4 partials below 16 kHz:
    # targets up to ~4 kHz). Not just even-heavy: resampling a low note keeps its
    # odd partials ~6 dB under the even ones at the right pitch
    up = (hp['n_partials'] >= 4 and np.isfinite(hp['odd_even_db'])
          and hp['odd_even_db'] < -15.0 and hr['odd_even_db'] - hp['odd_even_db'] > 15.0)
    out['octave_error'] = float(down or up)
    return out


TAIL_START_S = 1.0


def _tail_window(ref, sr, start_s=TAIL_START_S, min_s=0.5, floor_db=60.0):
    """(start, end) of the tail in seconds, or None if too short / at the noise floor."""
    end_s = len(ref) / sr - 0.05
    if end_s - start_s < min_s:
        return None
    fd = frame_db(ref)
    tail = fd[int(start_s * sr / 512):int(end_s * sr / 512)]
    if not len(tail) or np.median(tail) < fd.max() - floor_db:
        return None
    return start_s, end_s


def envelope_flutter_db(x, sr, start_s, end_s, band_hz=(6.0, 40.0), frame=1024, hop=128):
    """RMS (dB) of the loudness envelope's 6-40 Hz wobble over start_s..end_s."""
    seg = np.asarray(x[int(start_s * sr):int(end_s * sr)], dtype=np.float64)
    env = frame_db(seg, frame, hop)
    t = np.arange(len(env))
    if len(env) < 16:
        return float('nan')
    env = env - np.polyval(np.polyfit(t, env, 2), t)           # remove the decay curve
    F = np.fft.rfft(env * np.hanning(len(env)))
    f = np.fft.rfftfreq(len(env), hop / sr)
    F[(f < band_hz[0]) | (f > band_hz[1])] = 0.0
    wob = np.fft.irfft(F, len(env))
    return float(np.sqrt(np.mean(wob ** 2)) / np.sqrt(np.mean(np.hanning(len(env)) ** 2)))


def local_spectral_err(pred, ref, n_fft=2048, hop=512, floor_db=50.0):
    """Mean |log10 magnitude| error, each frame floored at its own peak - floor_db."""
    P, R = _stft_mag(pred, n_fft, hop), _stft_mag(ref, n_fft, hop)
    n = min(len(P), len(R))
    lp, lr = 20 * np.log10(P[:n] + EPS), 20 * np.log10(R[:n] + EPS)
    fl = np.maximum(lr.max(axis=1, keepdims=True), lp.max(axis=1, keepdims=True)) - floor_db
    keep = (lr > fl) | (lp > fl)
    err = np.abs(np.maximum(lp, fl) - np.maximum(lr, fl))
    return float(err[keep].mean() / 20.0) if keep.any() else float('nan')


def tail_metrics(pred, ref, sr, f0_hz):
    """Metrics of the decaying tail (see the module docstring)."""
    nan = float('nan')
    out = dict(tail_interpartial_excess_db=nan, tail_flutter_excess_db=nan, tail_spectral_err=nan)
    w = _tail_window(ref, sr)
    if w is None:
        return out
    a, b = w
    hp, hr = harmonic_structure(pred, sr, f0_hz, a, b), harmonic_structure(ref, sr, f0_hz, a, b)
    out['tail_interpartial_excess_db'] = hp['quarter_db'] - hr['quarter_db']
    out['tail_flutter_excess_db'] = envelope_flutter_db(pred, sr, a, b) - envelope_flutter_db(ref, sr, a, b)
    sl = slice(int(a * sr), int(b * sr))
    out['tail_spectral_err'] = local_spectral_err(pred[sl], ref[sl])
    return out


def compare(pred, ref, sr, target_hz=None):
    """All metrics for one (prediction, reference) pair."""
    pred, ref = _align(pred, ref)
    out = {'level_err_db': level_error_db(pred, ref)}
    p = level_match(pred, ref)
    out['pitch_offset_cents'] = pitch_offset_cents(p, ref, sr)
    out['mrstft'] = mrstft_distance(p, ref)
    out['mrstft_audible'] = mrstft_distance(p, ref, floor_db=60.0)
    out['hf_ratio_err_db'] = hf_ratio_err_db(p, ref, sr)
    out['centroid_err_cents'] = centroid_err_cents(p, ref, sr)
    out['envelope_err_db'] = envelope_err_db(p, ref)
    out['decay_rate_err_db_s'] = decay_rate_db_per_s(p, sr) - decay_rate_db_per_s(ref, sr)
    if target_hz is not None:
        out['sub_f0_excess_db'] = sub_f0_excess_db(p, ref, sr, target_hz)
        wp, wr = pitch_wobble_cents(p, sr, target_hz), pitch_wobble_cents(ref, sr, target_hz)
        out['pitch_wobble_cents'] = wp
        out['wobble_excess_cents'] = wp - wr
        fp, fr = f0_median_hz(p, sr, target_hz), f0_median_hz(ref, sr, target_hz)
        out['f0_pred_hz'], out['f0_ref_hz'] = fp, fr
        both = np.isfinite(fp) and np.isfinite(fr)
        pyin_cents = 1200.0 * np.log2(fp / fr) if both else float('nan')
        out['octave_error_pyin'] = float(abs(pyin_cents) > 600.0) if both else float('nan')
        out.update(harmonic_metrics(p, ref, sr, target_hz))
        out.update(tail_metrics(p, ref, sr, target_hz))
        # High notes keep only a few partials below Nyquist, so the spectral
        # cross-correlation can lock partial k onto k+1 (e.g. 5:4 = 386 cents).
        # pYIN is coarser (10-cent bins) but can't make that mistake: if the two
        # disagree by > 100 cents, trust pYIN.
        out['pitch_source'] = 'xcorr'
        if both and abs(pyin_cents) <= 600.0 and abs(out['pitch_offset_cents'] - pyin_cents) > 100.0:
            out['pitch_offset_cents'] = float(pyin_cents)
            out['pitch_source'] = 'pyin'
    return out
