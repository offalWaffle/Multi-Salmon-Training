#!/usr/bin/env python3
"""
Ceiling test for an explicit sinusoidal (DDSP-style) piano representation.

No training. Each real note is analysed into tracked partials plus a residual and
resynthesised at full sample rate, then scored against the original with the eval
harness (src.eval.metrics.compare), next to the DAC/SAME-L codec ceiling. It answers:
can a sines-based representation sound as good as the codec round trip at all? If
not, no DDSP-style model trained on it can either.

Systems written and scored per note:
    sines       tracked inharmonic partials only (per-frame frequency and amplitude)
    A_noise     sines + filtered noise modelled from the residual (64 ERB bands per
                5.8 ms frame): the ceiling of a pure DDSP-style model
    B_resid     sines + the real residual (the note with the partial bands notched
                out): the ceiling of a hybrid that keeps the real attack/soundboard
    C_param     parametric partials + the real residual. Per partial: frequency from a
                fitted stiff-string law f_k = k f0 sqrt(1 + B k^2), a double-exponential
                decay, and one beat (dB-domain sinusoid). About 7 numbers per partial,
                the compact form a network would predict across the keyboard
    codec       the codec ceiling WAV from the eval dir, when present

How the partials are tracked: the long-term spectrum gives each partial's position
(walking up from f0 by the last spacing, so inharmonic stretching is followed); each
frame then takes the peak near that position with parabolic interpolation. A partial
counts in a frame by its height over the local floor (25th percentile of +-2 f0):
the weight ramps 0 -> 1 between 6 and 14 dB, scales its amplitude and the depth of
its notch in the residual, so a partial that sinks into the noise hands over to the
residual instead of turning into a wandering tone.

Known limitation: the analysis window is long for low notes (186 ms at A0), so the
tracked partials have a soft attack. In B and C the residual carries the hammer
transient, which compensates; in A it does not.

    # the held-out notes of an eval run (listen/*/tgtNNN__gt.wav + codec ceiling):
    python scripts/sinusoidal_ceiling.py --eval-dir output/eval/same_exp10_4s
    # any WAVs, MIDI note parsed from the name (_NNN_vVVV.wav, tgtNNN, note_NNN):
    python scripts/sinusoidal_ceiling.py --wavs 'path/to/pianos/*_v080.wav' --out output/sines_ceiling

Writes <out>/<group>/tgtNNN_X__{gt,codec,sines,A_noise,B_resid,C_param}.wav,
<out>/sinusoidal_ceiling.csv (metrics), <out>/partial_params.csv (tier C parameters
per partial), and prints medians per system and per register.
"""

import argparse
import glob
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit
from scipy.signal import get_window, istft, stft

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.eval import metrics as M
from src.eval.baselines import resample_pitch_shift

COLS = ['mrstft_audible', 'tail_interpartial_excess_db', 'tail_flutter_excess_db', 'tail_spectral_err',
        'interpartial_excess_db', 'envelope_err_db', 'hf_ratio_err_db', 'decay_rate_err_db_s',
        'pitch_offset_cents']
SYSTEMS = ['codec', 'sines', 'A_noise', 'B_resid', 'C_param']
DIAG_MODES = ['attack', 'env', 'freq', 'track']
SWAP_SYSTEMS = ['model', 'resample', 'C_own', 'C_dry', 'C_src', 'C_src_rs', 'C_near']
EPS = 1e-12


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def db(x):
    return 20 * np.log10(np.abs(x) + EPS)


def win_len(f0, sr, lobe_frac):
    """Shortest power-of-2 Hann window whose main lobe (+-2 bins) is <= lobe_frac * f0."""
    n = 1024
    while 2 * sr / n > lobe_frac * f0 and n < 32768:
        n *= 2
    return n


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def partial_positions(x, sr, f0, fmax):
    """Long-term partial frequencies (Hz), following inharmonic stretching."""
    n = 65536 if f0 < 40 else 32768 if f0 < 120 else 16384
    seg = np.asarray(x[int(0.05 * sr):int(max(1.5, 0.05 + n / sr) * sr)], dtype=np.float64)
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)))
    P = (np.abs(np.fft.rfft(M._frames(seg, n, n // 4) * get_window('blackmanharris', n), axis=1)) ** 2).mean(0)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    pos, prev, step = [], 0.0, f0
    while prev + step < fmax:
        m = np.abs(freqs - (prev + step)) <= max(0.2 * f0, 4 * sr / n)
        f = freqs[m][np.argmax(P[m])]
        if pos:
            step = 0.5 * step + 0.5 * (f - prev)        # smoothed spacing, grows with B
            step = float(np.clip(step, 0.9 * f0, 2.0 * f0))
        pos.append(f)
        prev = f
    return np.array(pos)


def track_partials(x, sr, f0, centers):
    """Per-frame frequency, amplitude and presence weight of each partial.

    Returns t [T], freq [K,T], amp [K,T] (linear peak amplitude), w [K,T] in 0..1 and
    phase [K,T]: the cosine phase at each frame centre (frame centre = t, since the
    signal is padded by n/2)."""
    n = win_len(f0, sr, 0.4)
    hop = n // 8
    f, t, Z = stft(x, sr, window='hann', nperseg=n, noverlap=n - hop, nfft=2 * n, boundary='even')
    L = db(Z)                                           # 'spectrum' scaling: sine A -> A/2
    bin_hz = f[1]
    K, T = len(centers), len(t)
    freq, amp, w, phase = np.zeros((K, T)), np.zeros((K, T)), np.zeros((K, T)), np.zeros((K, T))
    cols = np.arange(T)
    for k, fc in enumerate(centers):
        lo = max(1, int(round((fc - 0.2 * f0) / bin_hz)))
        hi = min(len(f) - 1, int(round((fc + 0.2 * f0) / bin_hz)) + 1)
        i = lo + np.argmax(L[lo:hi], axis=0)
        a, b, c = L[i - 1, cols], L[i, cols], L[i + 1, cols]
        den = a - 2 * b + c
        p = np.where(np.abs(den) > EPS, 0.5 * (a - c) / np.where(np.abs(den) > EPS, den, 1), 0.0)
        p = np.clip(p, -0.5, 0.5)
        fr = (i + p) * bin_hz
        pk = b - 0.25 * (a - c) * p
        flo = max(1, int((fc - 2 * f0) / bin_hz))
        fhi = min(len(f), int((fc + 2 * f0) / bin_hz) + 1)
        floor = np.percentile(L[flo:fhi], 25, axis=0)
        wk = np.clip((pk - floor - 6.0) / 8.0, 0.0, 1.0)
        # FFT phase is referenced to the segment start t - n/2; the symmetric window adds
        # pi (f - f_bin)(n - 1)/sr when the peak is between bins
        ib = np.round(i + p).astype(int)
        phase[k] = (np.angle(Z[ib, cols]) + 2 * np.pi * fr * (n / 2) / sr
                    - np.pi * (fr - ib * bin_hz) * (n - 1) / sr)
        good = wk > 0.5
        hold = np.median(fr[good]) if good.any() else fc
        fr = np.where(good, fr, hold)
        freq[k] = median_filter(fr, size=5, mode='nearest')
        amp[k] = 2 * 10 ** (pk / 20)
        w[k] = wk
    return t, freq, amp, w, phase


def notch_residual(x, sr, f0, t_trk, freq, w):
    """The note with each present partial's band notched out (soft, weight-scaled)."""
    n = win_len(f0, sr, 0.2)                           # finer frequency resolution than tracking
    hop = n // 8
    f, t, Z = stft(x, sr, window='hann', nperseg=n, noverlap=n - hop, boundary='even')
    bin_hz = f[1]
    bw = 2 * sr / n                                     # full Hann main lobe
    G = np.ones(Z.shape)
    for k in range(len(freq)):
        fk = np.interp(t, t_trk, freq[k])
        wk = np.interp(t, t_trk, w[k])
        if wk.max() <= 0:
            continue
        lo = max(0, int((fk.min() - 2 * bw) / bin_hz) - 1)
        hi = min(len(f), int((fk.max() + 2 * bw) / bin_hz) + 2)
        d = np.abs(f[lo:hi, None] - fk[None, :])
        g = np.where(d <= bw, 0.0, np.where(d <= 2 * bw, 0.5 - 0.5 * np.cos(np.pi * (d - bw) / bw), 1.0))
        G[lo:hi] = np.minimum(G[lo:hi], 1 - wk[None, :] * (1 - g))
    _, r = istft(Z * G, sr, window='hann', nperseg=n, noverlap=n - hop, boundary=True)
    r = r[:len(x)]
    return np.pad(r, (0, len(x) - len(r)))


# ---------------------------------------------------------------------------
# synthesis
# ---------------------------------------------------------------------------

def locked_phase(t_trk, f, ph, ok, ts):
    """Phase track [n] that passes through the measured phase at every frame where the
    partial is present (constant frequency between frames, the 2 pi wrap chosen
    nearest the tracked frequency), and follows the tracked frequency elsewhere."""
    dt = np.diff(t_trk)
    pred = 2 * np.pi * 0.5 * (f[:-1] + f[1:]) * dt
    meas = ph[1:] - ph[:-1]
    meas = meas + 2 * np.pi * np.round((pred - meas) / (2 * np.pi))
    inc = np.where(ok[:-1] & ok[1:], meas, pred)
    j0 = int(np.argmax(ok)) if ok.any() else 0
    knots = np.concatenate([[0.0], np.cumsum(inc)])
    knots += (ph[j0] if ok.any() else 0.0) - knots[j0]
    # extrapolate before the first frame centre / after the last with the edge frequency
    out = np.interp(ts, t_trk, knots)
    out[ts < t_trk[0]] = knots[0] - 2 * np.pi * f[0] * (t_trk[0] - ts[ts < t_trk[0]])
    out[ts > t_trk[-1]] = knots[-1] + 2 * np.pi * f[-1] * (ts[ts > t_trk[-1]] - t_trk[-1])
    return out


def synth_tracked(t_trk, freq, amp, w, phase, n, sr, rng, lock=True):
    ts = np.arange(n) / sr
    y = np.zeros(n)
    for k in range(len(freq)):
        a = np.interp(ts, t_trk, amp[k] * w[k])
        if a.max() < 1e-7:
            continue
        fk = np.interp(ts, t_trk, freq[k])
        a[fk >= 0.49 * sr] = 0.0
        if lock:
            th = locked_phase(t_trk, freq[k], phase[k], w[k] > 0.5, ts)
        else:
            th = 2 * np.pi * np.cumsum(fk) / sr + rng.uniform(0, 2 * np.pi)
        y += a * np.cos(th)
    return y


def erb_bands(sr, n_fft, n_bands=64):
    """Bin -> band index on an ERB-rate scale."""
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    erb = 21.4 * np.log10(1 + 0.00437 * f)
    edges = np.linspace(0, erb[-1] + 1e-9, n_bands + 1)
    return np.clip(np.searchsorted(edges, erb, side='right') - 1, 0, n_bands - 1)


def synth_noise(r, sr, rng, n_fft=1024, n_bands=64):
    """Filtered noise with the residual's per-frame band energies."""
    hop = n_fft // 4
    _, _, R = stft(r, sr, window='hann', nperseg=n_fft, noverlap=n_fft - hop, boundary='even')
    band = erb_bands(sr, n_fft, n_bands)
    P = np.abs(R) ** 2
    E = np.zeros((n_bands, P.shape[1]))
    np.add.at(E, band, P)
    cnt = np.bincount(band, minlength=n_bands)[:, None]
    env = np.sqrt(E / np.maximum(cnt, 1))[band]         # band-mean magnitude back on bins
    phase = np.exp(2j * np.pi * rng.uniform(size=env.shape))
    _, y = istft(env * phase, sr, window='hann', nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
    y = y[:len(r)]
    return np.pad(y, (0, len(r) - len(y)))


def _ddecay(tau, a1, r1, a2, r2):
    return 20 * np.log10(10 ** (a1 / 20) * np.exp(-r1 * tau) + 10 ** (a2 / 20) * np.exp(-r2 * tau) + EPS)


def note_release(x, sr, hop=512):
    """(t_release, release dB/s) of the damper, from the note's frame level.

    The release is where the level falls 10 dB faster over the next 0.1 s than the
    natural decay of the 0.3 s before. (inf, 0) if the note rings to the end."""
    E = M.frame_db(np.asarray(x, dtype=np.float64), 2048, hop)
    t = (np.arange(len(E)) * hop + 1024) / sr
    dt = t[1] - t[0]
    a, b = max(1, int(round(0.1 / dt))), max(1, int(round(0.3 / dt)))
    for j in range(max(b, int(0.3 / dt)), len(t) - a):
        if E[j + a] - E[j] < (E[j] - E[j - b]) / 3 - 10:
            m = (t >= t[j]) & (E > E[j] - 40)
            m &= np.cumsum(~m) == 0                     # the first contiguous run only
            rate = -np.polyfit(t[m], E[m], 1)[0] if m.sum() >= 3 else (E[j] - E[j + a]) / (t[j + a] - t[j])
            return float(t[j]), float(max(rate, 0.0))
    return float('inf'), 0.0


def fit_partial(t, amp, w, phase, f_model, t_rel=float('inf')):
    """Double-exponential decay + one dB-domain beat for one partial's track, fitted up
    to the damper release."""
    L = db(amp)
    Lw = np.where(w > 0.5, L, -np.inf)
    ip = int(np.argmax(Lw))
    pk = Lw[ip]
    if not np.isfinite(pk):
        return None
    m = (np.arange(len(t)) >= ip) & (w > 0.5) & (L > pk - 60) & (t < t_rel)
    tau, y = t[m] - t[ip], L[m]
    # cosine phase at t = 0, back-propagated from the peak frame at the model frequency
    phi0 = float(np.mod(phase[ip] - 2 * np.pi * f_model * t[ip], 2 * np.pi))
    p = dict(t_peak=t[ip], peak_db=pk, phi0=phi0, a1=pk, r1=30.0, a2=-300.0, r2=0.0,
             beat_hz=0.0, beat_c=0.0, beat_s=0.0)
    if len(tau) < 4 or tau[-1] < 0.05:
        return p
    s, c = np.polyfit(tau, y, 1)
    r = float(np.clip(-s / 8.686, 0.01, 60.0))
    p.update(a1=c, r1=r)
    try:
        # soft-L1 so deep beating dips don't drag the curve down
        q, _ = curve_fit(_ddecay, tau, y, p0=[pk, min(3 * r, 150.0), pk - 10, r / 2],
                         bounds=([pk - 40, 0, pk - 80, 0], [pk + 10, 200, pk + 10, 200]),
                         method='trf', loss='soft_l1', f_scale=3.0, max_nfev=3000)
        if np.mean((_ddecay(tau, *q) - y) ** 2) < np.mean((s * tau + c - y) ** 2):
            p.update(a1=q[0], r1=q[1], a2=q[2], r2=q[3])
    except (RuntimeError, ValueError):
        pass
    e = y - _ddecay(tau, p['a1'], p['r1'], p['a2'], p['r2'])
    best = (np.sum(e ** 2), 0.0, 0.0, 0.0)
    for fb in np.arange(0.2, 6.0, 0.05):
        if tau[-1] * fb < 1.5:                          # need 1.5 cycles in the track
            continue
        A = np.stack([np.cos(2 * np.pi * fb * tau), np.sin(2 * np.pi * fb * tau)], 1)
        cs, *_ = np.linalg.lstsq(A, e, rcond=None)
        res = np.sum((e - A @ cs) ** 2)
        if res < best[0]:
            best = (res, fb, cs[0], cs[1])
    if best[1] > 0 and best[0] < 0.7 * np.sum(e ** 2):  # keep only a beat that explains >30%
        p.update(beat_hz=best[1], beat_c=best[2], beat_s=best[3])
    return p


def fit_inharmonicity(freq, amp, w):
    """(f0', B) from f_k = k f0' sqrt(1 + B k^2), amplitude-weighted over strong partials."""
    K = len(freq)
    k = np.arange(1, K + 1)
    fk = np.array([np.median(freq[i][w[i] > 0.5]) if (w[i] > 0.5).any() else np.nan for i in range(K)])
    e = np.array([np.max(amp[i] * w[i]) for i in range(K)])
    ok = np.isfinite(fk) & (db(e) > db(e.max()) - 40)
    if ok.sum() < 3:
        return fk[0], 0.0, fk
    # (f_k/k)^2 = f0'^2 + f0'^2 B k^2 : linear in k^2
    X = np.stack([np.ones(ok.sum()), k[ok] ** 2.0], 1)
    sw = np.sqrt(e[ok] / e.max())
    (c0, c1), *_ = np.linalg.lstsq(X * sw[:, None], (fk[ok] / k[ok]) ** 2 * sw, rcond=None)
    if c0 <= 0:
        return fk[0], 0.0, fk
    return float(np.sqrt(c0)), float(max(c1 / c0, 0.0)), fk


def c_partials(params, f0p, B, n, sr, release=(float('inf'), 0.0), attack_s=0.005, keep_db=60.0):
    """Tier C's partials: yields (index, model frequency, amplitude envelope [n], phi0)."""
    ts = np.arange(n) / sr
    top = max(p['peak_db'] for p in params if p is not None)
    for k, p in enumerate(params, start=1):
        if p is None or p['peak_db'] < top - keep_db:
            continue
        fk = k * f0p * np.sqrt(1 + B * k * k)
        if fk >= 0.49 * sr:
            break
        tau = ts - p['t_peak']
        env = _ddecay(tau, p['a1'], p['r1'], p['a2'], p['r2'])
        env += p['beat_c'] * np.cos(2 * np.pi * p['beat_hz'] * tau) + p['beat_s'] * np.sin(2 * np.pi * p['beat_hz'] * tau)
        env = np.minimum(env, p['peak_db'] + 6.0)       # cap back-extrapolation before the peak
        env -= release[1] * np.clip(ts - release[0], 0, None)
        yield k - 1, fk, 10 ** (env / 20) * np.clip(ts / attack_s, 0, 1), p['phi0']


def synth_param(params, f0p, B, n, sr, rng, lock=True, release=(float('inf'), 0.0)):
    ts = np.arange(n) / sr
    y = np.zeros(n)
    for _, fk, a, phi0 in c_partials(params, f0p, B, n, sr, release):
        phi = phi0 if lock else rng.uniform(0, 2 * np.pi)
        y += a * np.cos(2 * np.pi * fk * ts + phi)
    return y


def synth_hybrid(mode, params, f0p, B, release, t, freq, amp, w, phase, n, sr, xfade=(0.10, 0.15)):
    """Tier C with ONE ingredient swapped for its tracked version, on C's partial set:
        attack  tracked amplitude before xfade[0] s, raised-cosine into C's after xfade[1] s
        env     tracked amplitude throughout (C's frequency law and phase)
        freq    tracked, phase-locked frequency (C's amplitude envelope)
        track   both tracked: what C's partial set alone could reach"""
    ts = np.arange(n) / sr
    g = np.clip((ts - xfade[0]) / (xfade[1] - xfade[0]), 0, 1)
    g = 0.5 + 0.5 * np.cos(np.pi * g)                  # 1 -> 0 over the crossfade
    y = np.zeros(n)
    for i, fk, aC, phi0 in c_partials(params, f0p, B, n, sr, release):
        aT = np.interp(ts, t, amp[i] * w[i])
        a = {'attack': g * aT + (1 - g) * aC, 'env': aT, 'freq': aC, 'track': aT}[mode]
        if mode in ('freq', 'track'):
            th = locked_phase(t, freq[i], phase[i], w[i] > 0.5, ts)
        else:
            th = 2 * np.pi * fk * ts + phi0
        y += a * np.cos(th)
    return y


# ---------------------------------------------------------------------------
# tier E: each partial as 1-3 damped complex exponentials, fitted by ESPRIT
# ---------------------------------------------------------------------------

def esprit(y, r):
    """Fit y[m] ~ sum_c a_c z_c^m with r components. Returns z [r], a [r], residual energy."""
    N = len(y)
    L = int(min(max(r + 1, N // 3), 200))
    H = np.lib.stride_tricks.sliding_window_view(y, L).T          # L x (N - L + 1)
    _, U = np.linalg.eigh(H @ H.conj().T)
    U = U[:, ::-1][:, :r]                                         # signal subspace
    z = np.linalg.eigvals(np.linalg.lstsq(U[:-1], U[1:], rcond=None)[0])
    V = z[None, :] ** np.arange(N)[:, None]
    a = np.linalg.lstsq(V, y, rcond=None)[0]
    return z, a, float(np.sum(np.abs(y - V @ a) ** 2))


def esprit_partials(x, sr, f0, centers, release, bw_frac=0.1, min_bw=4.0, max_order=3, keep_db=60.0,
                    onset='band', rise_s=0.002):
    """Tier E analysis + synthesis.

    Each partial's band (+-bw, raised-cosine shoulders of bw/2) is cut from the
    note's spectrum and brought to baseband; 1..max_order damped exponentials are
    fitted by ESPRIT from the band's peak to the damper release (or until it is
    50 dB down). In front of the peak: onset='band' copies the band's own rise (which
    the band limit smears over ~1/bw); onset='step' starts the fitted decays at the
    note's onset with a rise_s raised-cosine ramp (the strike is sharp; the decays are
    extrapolated back to it, capped at 2x the band peak).
    The residual is the note with the same bands removed (complementary masks),
    so sum(bands) + residual == note exactly: all of E's error is model error.

    Returns (partials signal, residual, param rows)."""
    n = len(x)
    N2 = 2 * n                                                    # zero-pad: no wrap of the tails
    Xr = np.fft.rfft(np.asarray(x, dtype=np.float64), N2)
    df = sr / N2
    fb = np.arange(len(Xr)) * df
    ts = np.arange(n) / sr
    bw = float(np.clip(bw_frac * f0, min_bw, 0.3 * f0))
    sh = 0.5 * bw
    keep_mask = np.ones(len(Xr))
    t_rel, rel_rate = release
    fdb = M.frame_db(np.asarray(x, dtype=np.float64), 256, 64)
    note_on = int(np.argmax(fdb > fdb.max() - 30)) * 64 / sr       # first frame within 30 dB of the peak
    fits, top = [], 0.0
    for fc0 in centers:
        if fc0 + bw + sh >= 0.49 * sr:
            break
        bc = int(round(fc0 / df))
        fc = bc * df
        J = int(np.ceil((bw + sh) / df))
        j = np.arange(-J, J + 1)
        d = np.abs(j * df)
        g = np.where(d <= bw, 1.0, 0.5 + 0.5 * np.cos(np.pi * np.clip(d - bw, 0, sh) / sh))
        Mb = 1 << int(np.ceil(np.log2(4 * J + 2)))                # 2x oversampled baseband
        Y = np.zeros(Mb, complex)
        Y[j % Mb] = g * Xr[bc + j]
        y = np.fft.ifft(Y) * (Mb / N2)                            # analytic band at baseband
        fs_d = Mb * df
        y = y[:int(n / sr * fs_d)]                                 # drop the zero-padded half
        keep_mask[bc - J:bc + J + 1] -= g
        mag = np.abs(y)
        tt = np.arange(len(y)) / fs_d
        early = tt < min(t_rel, 1.0)
        ip = int(np.argmax(np.where(early, mag, 0)))
        pk = mag[ip]
        top = max(top, pk)
        fits.append(dict(fc=fc, y=y, fs_d=fs_d, tt=tt, ip=ip, pk=pk))
    resid = np.fft.irfft(Xr * keep_mask, N2)[:n]
    out = np.zeros(n)
    rows = []
    for k, F in enumerate(fits, start=1):
        y, fs_d, tt, ip, pk = F['y'], F['fs_d'], F['tt'], F['ip'], F['pk']
        if pk <= 0 or pk < top * 10 ** (-keep_db / 20):
            continue
        above = (np.abs(y) > pk * 10 ** (-50 / 20)) & (tt < t_rel)
        m1 = ip + 1 + int(np.argmax(~above[ip + 1:])) if (~above[ip + 1:]).any() else len(y)
        seg = y[ip:m1]
        best = None
        for r in range(1, max_order + 1):
            if len(seg) < 3 * r + 3:
                break
            z, a, res = esprit(seg, r)
            alpha = -np.log(np.abs(z) + EPS) * fs_d
            delta = np.angle(z) * fs_d / (2 * np.pi)
            if (alpha < -0.05).any() or (np.abs(delta) > bw + sh).any():
                continue                                          # growing or out-of-band: invalid
            cand = dict(r=r, a=a, alpha=alpha, delta=delta, res=res)
            if best is None or res < 0.8 * best['res']:            # an extra component must earn 20%
                best = cand
        if best is None:
            continue
        o = np.argsort(best['alpha'])                              # slowest component first
        a, alpha, delta = best['a'][o], best['alpha'][o], best['delta'][o]
        t_pk = tt[ip]
        on = np.abs(y[:ip + 1]) > 0.1 * pk                         # onset: first frame within 20 dB of peak
        t_on = tt[int(np.argmax(on))] if on.any() else 0.0
        tau = ts - t_pk
        sb = (a[None, :] * np.exp((-alpha[None, :] + 2j * np.pi * delta[None, :]) * tau[:, None])).sum(1)
        cap = 2 * pk
        sb *= np.minimum(1.0, cap / (np.abs(sb) + EPS))            # bound the back-extrapolation
        if onset == 'step':
            rise = np.clip((ts - note_on) / rise_s, 0, 1)
            rho = 0.5 - 0.5 * np.cos(np.pi * rise)
        else:
            rise = np.clip((ts - t_on) / max(t_pk - t_on, 1e-4), 0, 1)
            rho = np.where(ts >= t_pk, 1.0, 0.5 - 0.5 * np.cos(np.pi * rise)) * (ts >= t_on)
        if np.isfinite(t_rel):
            rho = rho * 10 ** (-rel_rate * np.clip(ts - t_rel, 0, None) / 20)
        out += 2 * np.real(sb * rho * np.exp(2j * np.pi * F['fc'] * ts))
        row = dict(k=k, fc=F['fc'], order=best['r'], t_on=t_on, t_peak=t_pk, peak_db=db(2 * pk),
                   fit_end=tt[m1 - 1], fit_err_db=10 * np.log10(best['res'] / (np.sum(np.abs(seg) ** 2) + EPS) + EPS))
        for c in range(max_order):
            ok = c < len(a)
            row.update({f'amp{c + 1}_db': db(2 * np.abs(a[c])) if ok else np.nan,
                        f'phase{c + 1}': np.angle(a[c]) if ok else np.nan,
                        f'decay{c + 1}_s': alpha[c] if ok else np.nan,
                        f'detune{c + 1}_hz': delta[c] if ok else np.nan})
        rows.append(row)
    return out, resid, rows


# ---------------------------------------------------------------------------
# per note
# ---------------------------------------------------------------------------

def fk_or(centers, freq, w):
    """Measured partial frequency where the partial is present, else the long-term peak."""
    return np.array([np.median(freq[i][w[i] > 0.5]) if (w[i] > 0.5).any() else centers[i]
                     for i in range(len(centers))])


def resynthesise(x, sr, midi, seed=0, lock=True, diagnose=False, esprit_model=False):
    rng = np.random.default_rng(seed)
    f0 = midi_hz(midi)
    centers = partial_positions(x, sr, f0, fmax=min(0.45 * sr, 20000.0))
    t, freq, amp, w, phase = track_partials(x, sr, f0, centers)
    n = len(x)
    sines = synth_tracked(t, freq, amp, w, phase, n, sr, rng, lock)
    resid = notch_residual(x, sr, f0, t, freq, w)
    # for use under ANOTHER note: notch every partial that is ever present, over the
    # whole note, so no faint tone of this pitch leaks into the other one
    present = (w > 0.5).any(1, keepdims=True)
    resid_hard = notch_residual(x, sr, f0, t, freq, np.broadcast_to(present, w.shape).astype(float))
    noise = synth_noise(resid, sr, rng)
    f0p, B, fk = fit_inharmonicity(freq, amp, w)
    fm = [(k + 1) * f0p * np.sqrt(1 + B * (k + 1) ** 2) for k in range(len(freq))]
    release = note_release(x, sr)
    params = [fit_partial(t, amp[k], w[k], phase[k], fm[k], release[0]) for k in range(len(freq))]
    param = synth_param(params, f0p, B, n, sr, rng, lock, release)
    rows = [dict(midi=midi, k=k + 1, f_measured=fk[k], f_model=fm[k],
                 **(p or {})) for k, p in enumerate(params)]
    info = dict(f0_fit=f0p, B=B, n_partials=len(centers), t_release=release[0], release_db_s=release[1],
                n_present=int(present.sum()),
                resid_db_re_note=float(db(M.rms(resid)) - db(M.rms(x))))
    out = dict(sines=sines, A_noise=sines + noise, B_resid=sines + resid, C_param=param + resid)
    parts = dict(C_dry=param, residual=resid, residual_hard=resid_hard)
    if esprit_model:
        e_dry, e_res, erows = esprit_partials(x, sr, f0, fk_or(centers, freq, w), release)
        out['E_esprit'] = e_dry + e_res
        if diagnose:                                               # sharp start at the note onset instead
            out['E_steprise'] = esprit_partials(x, sr, f0, fk_or(centers, freq, w), release, onset='step')[0] + e_res
        parts.update(E_dry=e_dry, E_residual=e_res)
        info.update(e_resid_db_re_note=float(db(M.rms(e_res)) - db(M.rms(x))),
                    e_order_mean=float(np.mean([r['order'] for r in erows])) if erows else np.nan)
        rows_e = [dict(midi=midi, **r) for r in erows]
    else:
        rows_e = []
    if diagnose:
        for mode in DIAG_MODES:
            out[f'H_{mode}'] = synth_hybrid(mode, params, f0p, B, release, t, freq, amp, w, phase, n, sr) + resid
    return out, parts, info, rows, rows_e


def load(p):
    x, sr = sf.read(str(p), always_2d=True)
    return x.mean(1), sr


def fit_len(y, n):
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def write(path, y, sr):
    sf.write(path, np.asarray(y, dtype=np.float32), sr, subtype='FLOAT')


def residual_tour(od, sr, gap_s=0.75):
    """All of a group's residuals at their true level, low to high, in one file."""
    files = sorted(od.glob('tgt*__residual.wav'), key=lambda f: int(re.search(r'tgt(\d+)', f.name).group(1)))
    if not files:
        return
    gap = np.zeros(int(gap_s * sr))
    write(od / 'residual_tour.wav', np.concatenate([np.concatenate([load(f)[0], gap]) for f in files]), sr)


def collect(args):
    """notes: [(group, tag, midi, gt_path, codec_path|None)];
    pairs: [(listen_dir_name, group, src_midi, tgt_tag, tgt_midi, {extra system: wav})]"""
    items, pairs = [], []
    if args.eval_dir:
        seen = set()
        for d in sorted(p for p in (Path(args.eval_dir) / 'listen').iterdir() if p.is_dir()):
            group = re.sub(r'_src\d+.*$', '', d.name)
            ms = re.search(r'src(\d+)', d.name)
            for gtp in sorted(d.glob('tgt*__gt.wav')):
                tag = gtp.name[:-len('__gt.wav')]
                midi = int(re.search(r'tgt(\d+)', tag).group(1))
                if ms:
                    extra = {}
                    models = sorted(d.glob(f'{tag}__model*{args.model_system or ""}*.wav'))
                    if models:
                        extra['model'] = models[0]
                    if (d / f'{tag}__resample.wav').exists():
                        extra['resample'] = d / f'{tag}__resample.wav'
                    pairs.append((d.name, group, int(ms.group(1)), tag, midi, extra))
                if (group, tag) in seen:
                    continue
                seen.add((group, tag))
                codec = d / f'{tag}__codec_ceiling.wav'
                items.append((group, tag, midi, gtp, codec if codec.exists() else None))
    for pat in args.wavs or []:
        for p in sorted(glob.glob(pat)):
            p = Path(p)
            m = re.search(r'_(\d{3})_v(\d{3})\.wav$', p.name)
            if m:                                       # VST naming: group by piano AND velocity
                items.append((f'{p.parent.name}_v{m.group(2)}', p.stem, int(m.group(1)), p, None))
                continue
            m = re.search(r'(?:tgt|note_)(\d{2,3})', p.name)
            if not m:
                print(f'  skip (no MIDI in name): {p.name}')
                continue
            items.append((p.parent.name, p.stem, int(m.group(1)), p, None))
    return items, pairs


def summarise(df, systems, title):
    order = [s for s in systems if s in set(df.system)]
    pd.set_option('display.width', 240)
    print(f'\n## {title}, medians (lower |value| is better)\n')
    print(df.groupby('system')[COLS].median().reindex(order).round(3).to_string())
    for col in ['mrstft_audible', 'tail_interpartial_excess_db']:
        print(f'\n{col} by target register')
        print(df.groupby(['system', 'register'], observed=True)[col].median().unstack()
              .reindex(order).round(3).to_string())


def diagnose_report(df):
    """How much of C's gap to the tracked sines each swapped ingredient closes."""
    cols = ['mrstft_audible', 'envelope_err_db', 'tail_spectral_err', 'hf_ratio_err_db']
    med = lambda d: d.groupby(['register', 'system'], observed=True)[cols].median()
    m = med(df)
    rows = []
    for reg in m.index.get_level_values(0).unique():
        c, top = m.loc[(reg, 'C_param')], m.loc[(reg, 'B_resid')]
        for mode in DIAG_MODES:
            h = m.loc[(reg, f'H_{mode}')]
            gap = (c['mrstft_audible'] - top['mrstft_audible'])
            rows.append(dict(register=reg, swapped=mode, mrstft_audible=h['mrstft_audible'],
                             closes_pct_of_gap=100 * (c['mrstft_audible'] - h['mrstft_audible']) / gap if gap else np.nan,
                             envelope_err_db=h['envelope_err_db'], hf_ratio_err_db=h['hf_ratio_err_db']))
        rows.append(dict(register=reg, swapped='(none: C_param)', mrstft_audible=c['mrstft_audible'],
                         closes_pct_of_gap=0.0, envelope_err_db=c['envelope_err_db'], hf_ratio_err_db=c['hf_ratio_err_db']))
        rows.append(dict(register=reg, swapped='(B_resid: all tracked)', mrstft_audible=top['mrstft_audible'],
                         closes_pct_of_gap=100.0, envelope_err_db=top['envelope_err_db'], hf_ratio_err_db=top['hf_ratio_err_db']))
    print('\n## diagnosis: share of the C_param -> B_resid gap (mrstft_audible) each tracked ingredient closes\n')
    print(pd.DataFrame(rows).set_index(['register', 'swapped']).round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval-dir', help='eval run whose listen/*/tgtNNN__gt.wav notes are used')
    ap.add_argument('--wavs', nargs='+', help='glob(s) of WAVs with the MIDI note in the name')
    ap.add_argument('--out', help='output dir (default <eval-dir>/sinusoidal_ceiling)')
    ap.add_argument('--random-phase', action='store_true',
                    help='random partial phases (plain DDSP oscillators) instead of measured ones')
    ap.add_argument('--model-system', help='substring picking the adapter output in listen/ for the '
                                           'swap table (default: first model file)')
    ap.add_argument('--diagnose', action='store_true',
                    help='add the H_* hybrid tiers that split C\'s error into attack / envelope / frequency')
    ap.add_argument('--no-swap', action='store_true', help='skip the residual swap')
    ap.add_argument('--esprit', action='store_true',
                    help='add tier E: 1-3 damped exponentials per partial (ESPRIT) + its own band residual')
    ap.add_argument('--sources', type=int, nargs='+', default=[36, 48, 60, 72, 84],
                    help='source notes for the swap pairs in --wavs mode (default: the eval\'s C2-C6)')
    args = ap.parse_args()
    if not (args.eval_dir or args.wavs):
        ap.error('give --eval-dir and/or --wavs')
    out = Path(args.out or Path(args.eval_dir or 'output') / 'sinusoidal_ceiling')
    items, pairs = collect(args)
    print(f'{len(items)} notes, {len(pairs)} source->target pairs -> {out}')
    rows, prow, erow, notes = [], [], [], {}
    for group, tag, midi, gtp, codec in items:
        t0 = time.time()
        ref, sr = load(gtp)
        sig, parts, info, pr, pe = resynthesise(ref, sr, midi, lock=not args.random_phase, diagnose=args.diagnose,
                                                esprit_model=args.esprit)
        erow += [dict(group=group, **r) for r in pe]
        notes[(group, midi)] = dict(ref=ref, sr=sr, tag=tag, **parts)
        if codec is not None:
            sig = dict(codec=load(codec)[0], **sig)
        od = out / group
        od.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gtp, od / f'{tag}__gt.wav')
        for name in ('residual', 'residual_hard'):
            write(od / f'{tag}__{name}.wav', parts[name], sr)
        f0 = midi_hz(midi)
        for name, y in sig.items():
            if name != 'codec':
                write(od / f'{tag}__{name}.wav', y, sr)
            else:
                shutil.copyfile(codec, od / f'{tag}__codec.wav')
            m = M.compare(y, ref, sr, target_hz=f0)
            rows.append(dict(group=group, tag=tag, midi=midi, system=name, **info,
                             **{k: m.get(k, np.nan) for k in COLS}))
        prow += [dict(group=group, **r) for r in pr]
        print(f'  {group} {tag}: {info["n_present"]} partials, B={info["B"]:.2e}, '
              f'release {info["t_release"]:.2f} s @ {info["release_db_s"]:.0f} dB/s, '
              f'residual {info["resid_db_re_note"]:.1f} dB  ({time.time() - t0:.1f} s)', flush=True)
    for group in sorted({g for g, *_ in items}):
        residual_tour(out / group, notes[next(k for k in notes if k[0] == group)]['sr'])
    df = pd.DataFrame(rows)
    df.to_csv(out / 'sinusoidal_ceiling.csv', index=False)
    pd.DataFrame(prow).to_csv(out / 'partial_params.csv', index=False)
    if erow:
        pd.DataFrame(erow).to_csv(out / 'esprit_params.csv', index=False)
    df['register'] = pd.cut(df.midi, [20, 47, 71, 108], labels=['low', 'mid', 'high'])
    systems = SYSTEMS[:-1] + ([f'H_{m}' for m in DIAG_MODES] if args.diagnose else []) + ['C_param'] \
        + (['E_steprise', 'E_esprit'] if args.esprit and args.diagnose else ['E_esprit'] if args.esprit else [])
    summarise(df, systems, f'oracle: {len(items)} notes rebuilt from their own analysis')
    if args.diagnose:
        diagnose_report(df)
    if args.no_swap:
        return

    # ---- residual swap: target partials (C, fitted on the target) + a residual that
    # does NOT come from the target. With --wavs (no eval pairs), every --sources note
    # of a group is paired with every other note of that group.
    if not pairs:
        for (group, midi), nt in sorted(notes.items()):
            for src in args.sources:
                if (group, src) in notes and src != midi:
                    pairs.append((f'{group}_src{src:03d}', group, src, nt['tag'], midi, {}))
    srows = []
    for lname, group, src, tag, tgt, extra in pairs:
        if src == tgt or (group, src) not in notes or (group, tgt) not in notes:
            continue
        T, S = notes[(group, tgt)], notes[(group, src)]
        sr, n = T['sr'], len(T['ref'])
        others = [m for (g, m) in notes if g == group and m != tgt]
        near = notes[(group, min(others, key=lambda m: abs(m - tgt)))]
        sig = {k: fit_len(load(v)[0], n) for k, v in extra.items()}
        sig.update(
            C_dry=T['C_dry'],
            C_own=T['C_dry'] + T['residual'],
            C_src=T['C_dry'] + fit_len(S['residual_hard'], n),
            C_src_rs=T['C_dry'] + resample_pitch_shift(S['residual_hard'], tgt - src, n),
            C_near=T['C_dry'] + fit_len(near['residual_hard'], n),
        )
        od = out / 'swap' / lname
        od.mkdir(parents=True, exist_ok=True)
        write(od / f'{tag}__gt.wav', T['ref'], sr)
        for name, y in sig.items():
            if name not in extra:
                write(od / f'{tag}__{name}.wav', y, sr)
            m = M.compare(y, T['ref'], sr, target_hz=midi_hz(tgt))
            srows.append(dict(group=group, src_midi=src, midi=tgt, system=name,
                              **{k: m.get(k, np.nan) for k in COLS}))
    if srows:
        sd = pd.DataFrame(srows)
        sd.to_csv(out / 'residual_swap.csv', index=False)
        sd['register'] = pd.cut(sd.midi, [20, 47, 71, 108], labels=['low', 'mid', 'high'])
        summarise(sd, SWAP_SYSTEMS, f'residual swap: {sd[["src_midi", "midi"]].drop_duplicates().shape[0]} '
                                    f'source->target pairs (src != tgt)')


if __name__ == '__main__':
    main()
