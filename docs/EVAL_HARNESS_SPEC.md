# Spec - Evaluation harness (held-out pianos + objective audio metrics)

**Status:** implemented · **Owner files:** `scripts/evaluate_adapter.py`, `scripts/make_lopo_split.py`,
`src/eval/`, `tests/test_eval_metrics.py` · **Run cost:** offline, ~5 min per checkpoint on MPS, no
effect on training speed.

---

## 1. Problem

The project's goal is commercial-grade sound from **one note of an unseen piano**. The only number the
project had was the latent validation loss (0.323), which has two problems:

1. **It measures the wrong task.** `prepare_vst_piano.py` holds out ~9 notes from *every*
   (piano, velocity) group, so all 8 pianos are in training. Validation asks "fill in a missing note of a
   piano you've heard", not "generalise to a new piano".
2. **It measures the wrong domain.** A cosine/log-magnitude distance between DAC latents doesn't say whether
   the note is in tune, too dull, or decays wrongly, and it can't be compared across loss changes
   (adding the STFT term changed what "val loss" means).

There was also no reference point: nothing showed how good the codec itself is (the ceiling) or how a
plain sampler stretch would do (the floor the model must beat).

## 2. Goals / non-goals

**Goals**
- Hold out whole pianos for training and evaluation, cloud-pipeline compatible.
- Score generated notes in the audio domain against the real VST note, with metrics that map to audible
  faults (tuning, blur, brightness, envelope, decay/buzz, loudness).
- Always report a ceiling (DAC round trip) and a floor (naive resampling) next to each model.
- Break results down by target register and interval size, and emit WAVs for A/B listening.
- Compare several checkpoints in one run.

**Non-goals (for now)**
- Running inside the training loop (it is deliberately offline; see §7).
- Perceptual embedding metrics (FAD / CLAP), real-recording sources, velocity translation, and scoring
  beyond the 2 s training window. See §9.

## 3. Components

| Piece | Responsibility |
|---|---|
| `scripts/make_lopo_split.py` | Write a leave-one-piano-out manifest to `config/splits/<name>.json` |
| `DACPitchPairDataset(files=...)` | Optional explicit file list (paths relative to `latent_dir`) instead of globbing a directory |
| `scripts/train_dac_adapter.py --split` | Train from a manifest; checkpoints/logs go to `<dir>_<split name>` |
| `src/eval/metrics.py` | Pure-numpy metrics + `compare(pred, ref, sr, target_hz)` |
| `src/eval/baselines.py` | `resample_pitch_shift` (polyphase resampling, exact ratio) |
| `scripts/evaluate_adapter.py` | Render all systems, score, aggregate, write reports and listening WAVs |
| `tests/test_eval_metrics.py` | Metric sanity tests on synthetic inharmonic, decaying tones |

## 4. Split manifest

```json
{
 "name": "lopo_german_concert",
 "latent_dir": "data/vst_latents",
 "holdout_pianos": ["German_Concert_for_salmon"],
 "train_pianos": ["American_Small_Studio", "..."],
 "val_stride": 3,
 "train": ["train/sample_000000.pt", "val/sample_000004.pt", "..."],
 "val":   ["train/sample_000993.pt", "..."]
}
```

- Built from the latents' own metadata (`file_path` parent dir = piano type), reading both `train/` and
  `val/` of the existing split, so no latents are re-encoded, moved or copied.
- **Train** = every latent of the non-held-out pianos. **Val** (for in-training checkpoint selection only)
  = every `val_stride`-th note of each held-out (piano, velocity) group. Pairs grow as notes², so full
  val would be ~23k pairs per epoch, and the eval script scores all notes anyway.
- Paths are relative so the JSON travels in the code tarball (`cloud/upload.sh`). Symlinked directories
  were rejected because rclone skips symlinks.
- The training config (including `data.split_file`) is embedded in each checkpoint. The evaluator reads it
  to know which pianos the checkpoint has seen.

## 5. Evaluation protocol

For each `(piano, velocity, source note, target note)` (defaults: held-out pianos of the first
checkpoint, else all; velocity 80; sources C2 C3 C4 C5 C6; targets 21–108 step 1):

**Input preparation mirrors training.** Take the first `--context` = 4 s of the raw WAV (the
`prepare_vst_piano.py` length), peak-normalise to 0.95, DAC-encode, and crop the latent to `--duration` = 2 s
(172 frames). Decoded audio is multiplied by the inverse of the input gain, so outputs are on the raw WAV's
scale. The reference is the raw ground-truth WAV, cropped to the same 88,064 samples.

**Systems**

| System | Definition | Role |
|---|---|---|
| `codec_ceiling` | encode → decode the real target | Best possible for any DAC-latent adapter |
| `resample` | source resampled by 2^(-n/12) and played at 44.1 kHz | Plain-sampler floor |
| `model:<dir>/<stem>` | stripper → injector(src, tgt) → decode, batched | The checkpoint(s) under test |

**Multi-anchor mode** (`--anchors a1 a2 ...`): instead of one source per job, each (piano, velocity)
is "recorded" at the anchor notes, and every target is rendered from the nearest anchor
(`resample@nearest`, `model@nearest:*`). Between two anchors, `model@blend:*` mixes the two
target-pitch latents by inverse distance. `src_midi` / `interval` then mean nearest anchor / distance
to it. Roadmap: [`MULTI_ANCHOR_PLAN.md`](MULTI_ANCHOR_PLAN.md).

## 6. Metrics

All metrics except `level_err_db` are computed after RMS-matching the prediction to the reference.
Lower |value| is better.

| Metric | Definition | Audible fault |
|---|---|---|
| `pitch_offset_cents` | Argmax (parabolic-refined) of the cross-correlation of time-averaged log-magnitude spectra on a 5-cent log-frequency grid, 25 Hz–20 kHz, first 1.5 s, lag ±600 cents. Falls back to the pYIN difference when the two disagree by > 100 cents. | Out of tune |
| `wrong_note` | share with \|pitch offset\| > 50 cents | Wrong key |
| `octave_error` | From the harmonic structure at full sample rate, 0.05–1.0 s (Blackman-Harris, FFT 16k–64k by register). Partials 1–10 below 16 kHz are found as peaks near k·f0 (following inharmonicity). **Down**: power midway between partials within 10 dB of the partials, > 10 dB above the reference's, and 6 dB above the 1/4-point level (a tone, not noise). **Up**: odd partials > 15 dB under the even ones and > 15 dB weaker relative to them than in the reference (≥ 4 partials, so targets up to ~4 kHz) | Octave slip |
| `octave_error_pyin` | the previous check: pYIN median f0 (16 kHz, search 1/2.2×–2.2× target) > 600 cents from the reference's. Kept in `per_item.csv` only: it false-alarms above ~note 100 (few partials survive 16 kHz) and on notes with weak odd partials (G1/G♯1, odd −9 dB). On the experiment-5 listen set it flagged 12% of SAME-L codec round trips | — |
| `interpartial_excess_db` | power at the 1/4 and 3/4 points between neighbouring partials vs the partials, pred minus ref, dB (same analysis as `octave_error`) | Hiss / roughness between partials |
| `subharmonic_excess_db` | (midpoint minus 1/4-point level) of pred minus that of ref: a sub-octave series f0/2, 3f0/2, … standing above the broadband noise | Growl / octave-down tone |
| `tail_interpartial_excess_db` | `interpartial_excess_db` over the tail, 1 s to the end. NaN if the tail is under 0.5 s or the reference's tail median frame is > 60 dB under its peak frame (decayed into the noise floor). The whole-note metrics are dominated by the attack, and `mrstft_audible`'s −60 dB floor hides most of a decay | Hiss / grain filling in as the note dies away |
| `tail_flutter_excess_db` | RMS of the 6–40 Hz band of the detrended (quadratic) dB loudness envelope over the tail (1024-sample frames, hop 128), pred minus ref, dB. String beating below 6 Hz is excluded | Frame-rate pumping (SAME-L: 10.8 Hz) |
| `tail_spectral_err` | mean \|log10 magnitude\| error over the tail, FFT 2048, each frame floored at its own peak − 50 dB, so quiet frames are judged against their own level | Any tail fault |
| `mrstft` | mean over FFT 512/1024/2048/4096 of spectral convergence + log-magnitude L1 (floor −100 dB re peak) | Overall spectral distance |
| `hf_ratio_err_db` | difference in energy share above 4 kHz | Low-pass blur (negative = duller) |
| `centroid_err_cents` | energy-weighted mean spectral centroid ratio | Brightness |
| `envelope_err_db` | mean \|Δ\| of frame-RMS dB (2048/512) over frames within 60 dB of the reference peak | Attack/decay shape |
| `decay_rate_err_db_s` | difference in the linear dB-vs-time slope fitted from peak + 0.1 s | Dies too fast (−) or rings / buzzes (+) |
| `level_err_db` | raw RMS ratio before level matching | Loudness across the keyboard |
| `sub_f0_excess_db` | energy share in [20 Hz, 0.8·f0) of pred minus ref, dB (floor −70 dB), first 1.5 s | Spurious low tone / hum |
| `pitch_wobble_cents` | RMS of the frame-by-frame pitch track after a linear detrend, 0.1–1.5 s. Each partial up to 6 kHz (≥ −40 dB) is located in the time-averaged spectrum, so stretch is handled, then tracked per frame by parabolic interpolation (FFT 2048–8192 scaled to the note, hop 256), and the partials are power-averaged | Warble / wow |
| `wobble_excess_cents` | `pitch_wobble_cents` of pred minus ref (real strings beat a little: ~1 cent) | Warble added by the model |

Pitch is measured **relative to the real note, not nominal MIDI**, so a piano's stretch tuning counts
as correct. The cross-correlation matches the whole (inharmonic) partial pattern, which is robust in the
bass. Near the top of the range only a few partials sit below Nyquist and the correlation can lock partial
k onto k+1 (5:4 ≈ 386 cents). The pYIN fallback covers this, and `pitch_source` in `per_item.csv`
records which estimate was used.

## 7. Why offline, not in the training loop

Scoring one checkpoint costs ~440 DAC decodes plus pYIN tracking (~5 min on MPS), so doing that every
epoch would dominate training. Training is unaffected: `--split` only changes which files are loaded, and
its val set is smaller (90 vs 216 latents). The intended loop is to score `checkpoint_epoch_N.pt` files
after (or alongside) a run. The existing per-step cost is `stft_loss_weight > 0`, which already decodes 4
samples per training step. This harness is the tool for deciding whether that cost buys audible quality.

## 8. Outputs

`output/eval/<run>/` (default `<timestamp>`):
- `per_item.csv`: one row per item × system, with all metrics, `pitch_source`, `f0_pred_hz`/`f0_ref_hz`,
  `register`, `interval`, `piano_in_train`.
- `summary.md` / `summary.json`: means by system, by system × register (low 21–47, mid 48–71, high
  72–108), and by system × |interval| (0, 1–2, 3–7, 8–12, 13–24, 25+).
- `listen/<piano>_v<vel>_src<midi>_<name>/tgt<midi>_<name>__{gt,codec_ceiling,resample,model_*}.wav`:
  level-matched to the ground truth (peak-guarded), for targets A0, C2–C8.

CLI flags: `--checkpoint` (0..n), `--pianos`, `--velocities`, `--source-midis`, `--midi-low/high`,
`--target-step`, `--anchors`, `--listen-targets`, `--duration`, `--context`, `--batch-size`, `--no-codec-ceiling`,
`--no-resample`, `--out-dir`, `--device`.

## 9. Validation & known limitations

**Tests** (`python -m unittest tests.test_eval_metrics`): identical signals give zero, ±30/−100-cent
detuning recovered within 4 cents at 55 Hz / 262 Hz / 1.76 kHz, octave error flagged, −6.02 dB level,
analytic decay slope recovered within 1 dB/s, a duller tone reads negative on HF ratio and centroid, and
the resampling baseline is tuned within 4 cents for −7/+2/+12 semitones.

**Limitations**
- Only the first 2 s are scored (training crop). Long piano tails are out of scope until training covers them.
- Ground truth is the same physical-modelling VST used for training. The harness doesn't measure the gap to
  real recorded sources.
- `level_err_db` for models is only indicative: training data is peak-normalised, so the model cannot
  learn register loudness.
- pYIN uses 10-cent bins, so fallback pitch values are coarse.
- No perceptual embedding metric (FAD/CLAP) yet.

## 10. First results (baseline for future work)

`checkpoints/dac_adapter/best_model.pt` (epoch 97, **trained on all pianos**, so optimistic) on
German Concert, v80, 5 sources × 88 targets:

| | pitch \|cents\| | MR-STFT | HF ratio dB | envelope dB | decay dB/s |
|---|---|---|---|---|---|
| codec_ceiling | 0.16 | 0.36 | −1.1 | 0.45 | +0.3 |
| resample | 27.6 | 1.27 | +4.5 | 9.6 | −35.6 |
| model | 0.32 | 0.78 | −3.7 | 8.65 | −8.0 |

Findings:
- Pitch is solved, including stretch tuning.
- The codec ceiling is high, so the adapter, not DAC, accounts for most of the gap.
- The model's notes are duller (−141 cents centroid) and decay ~8 dB/s too fast, ~13 dB/s in the mid register.
- For shifts ≤ 7 semitones, resampling has a far better envelope (~2 dB vs ~10–11 dB).
- Model outputs for one target from different sources are closer to each other (MR-STFT 0.3–0.6) than to
  the truth (0.8–0.9). The model emits a per-target-pitch template, which is the regression-to-the-mean signature.

### Held-out baseline (true one-shot)

`checkpoints/dac_adapter_lopo_german_concert/best_model.pt`: trained with
`config/dac_adapter_matched_baseline.yaml --split config/splits/lopo_german_concert.json` (100 epochs,
best held-out val 0.3014). Same protocol, German Concert never seen
(`output/eval/lopo_german_concert_matched/`):

| | pitch \|cents\| | wrong note | octave err | MR-STFT | HF ratio dB | centroid cents | envelope dB | decay dB/s |
|---|---|---|---|---|---|---|---|---|
| held-out model | 6.20 | 1% | 7% | 0.85 | −6.8 | −235 | 8.98 | −7.6 |
| seen model (above) | 0.32 | 0% | 0% | 0.78 | −3.7 | −141 | 8.65 | −8.0 |

Findings:
- From sources C2, C3, C5 and C6, the held-out and seen models score almost the same (MR-STFT
  0.76–0.79 vs 0.76–0.79; envelope within 0.3 dB). The seen model wasn't using its knowledge of the
  piano either, which is consistent with the per-target template. The cost of not having seen the piano
  is mostly brightness (−235 vs −141 cents): the template comes from darker training pianos.
- Source C4 accounts for most of the gap: MR-STFT 1.10, 23% octave errors, and 13–19 dB envelope error
  for targets G3–D♯5, even 1 semitone away.
- The octave errors at targets 31, 32 and 59 occur from every source while xcorr reads ~0 cents. These
  are probably pYIN locking onto a weak fundamental, not wrong notes.

Checkpoint selection: the latent val loss can't pick checkpoints. It kept improving while source C4
grew a ~98 Hz hum, from epoch 69 on. `scripts/score_checkpoints.py` scores every checkpoint of a run in
the audio domain and selects by mean MR-STFT, excluding checkpoints whose worst source is > 0.15 above
the mean. On this run it picks epoch 59 (0.82, worst 0.85) over the lowest-val-loss epoch 80 (0.87,
worst 1.08).

## 11. Quick-iteration experiments (German Concert held out)

Protocol: a 20-epoch latent-only baseline (`config/quick_baseline.yaml`), then 5-epoch fine-tunes from
its audio-selected checkpoint, each scanned with `score_checkpoints.py` and the selection given the full
eval (5 sources x 88 targets). The runs go unattended on vast.ai (`cloud/quick_experiment*.sh`).

### Experiment 1: windowed STFT loss (`output/eval/quick_exp1/`)

The STFT loss decodes a random 0.5 s window (plus 8 context frames, within 0.1% of a full decode) and
compares it with target audio decoded once and cached. Cost: 9.2 vs 12.2 it/s on the same host.

| | MR-STFT | envelope dB | decay dB/s | centroid cents | HF ratio dB | sub-f0 dB |
|---|---|---|---|---|---|---|
| quick baseline (20 ep) | 0.87 | 9.74 | −10.1 | −196 | −2.0 | +5.0 |
| control (+5 ep, latent only) | 0.85 | 9.44 | −9.8 | −197 | −2.8 | +4.8 |
| **STFT fine-tune (+5 ep)** | **0.73** | **1.65** | **−1.1** | **−100** | −3.8 | +3.1 |

- The gain comes from the loss, not the extra epochs: the control gained 0.02, the STFT fine-tune 0.14.
  It also beats the 100-epoch run's best checkpoint (0.82).
- Envelope and decay are essentially fixed. In the low and mid registers brightness is close (−13 and
  −31 cents) and the bass boom is gone.
- The high register is unchanged (0.56 vs 0.55) and still dull (HF ratio −6.9 dB, centroid −208 cents).
- The 20-epoch schedule avoids the C4 failure: worst source 0.88 vs mean 0.86.

### Pitch warble

By ear the outputs warble. Measured with `pitch_wobble_cents` on the listening set (median, cents RMS):
real note 0.9, DAC round trip 1.7, baseline 6.8, control 5.6, STFT fine-tune 8.0. The adapter causes it,
and the magnitude STFT loss (bins of 20–80 Hz) can't see it. Over the full eval (mean
`wobble_excess_cents`): codec ceiling 1.3, baseline 13.2, STFT fine-tune 20.9. The STFT fine-tune is
worse in the low and mid registers (29 / 34 vs 24 / 13).

### Experiment 2: per-partial pitch loss (failed; `output/eval/quick_exp2/`)

`_partial_pitch_loss` takes, for each strong target partial, the power-weighted frequency within ±2 bins
per frame, for pred and target, and penalises the cents gap. It was added to the STFT fine-tune at weight
1 and 3. Both runs collapsed: MR-STFT 1.87 / 2.27, 97–98% wrong notes, level −9 / −15 dB.

- The loss is sound at its minimum. Against the real target it scores 0.27 for the STFT fine-tune
  output, ~4 for noise or silence, 1–9 for notes 0.1–7 semitones off, and 3.5 an octave up (so it is
  non-convex).
- The model left its basin within ~400 steps: direction loss 0.3 → 0.76 and pitch loss up to ~5, with
  no recovery. The likely cause is huge, noisy early gradients from dividing by near-zero band power
  (eps 1e-8). Adam then takes full-size steps in those directions.
- Lesson: before a full run, test a new audio loss against degenerate outputs, then in a ~10-minute live
  run that aborts if the latent loss rises.
- Retry plan: a relative power floor, a capped per-frame gap, weight 0.1–0.3 and LR warm-up.

## 12. Codec ceiling comparison (`scripts/compare_codecs.py`, `output/eval/codec_compare/`)

DAC's round trip has audible artefacts. All 88 German Concert keys at v80 were round-tripped through
each candidate (first 2 s, vs the original):

| codec | latent | MR-STFT | HF ratio dB | centroid cents | envelope dB | decay dB/s | wobble excess | license |
|---|---|---|---|---|---|---|---|---|
| DAC 44k, RVQ 9 (current) | 1024-d @ 86 Hz | 0.37 | −1.2 | −34 | 0.43 | +0.25 | 0.88 | MIT |
| DAC 44k, no RVQ | 1024-d @ 86 Hz | 0.61 | −6.0 | −158 | 1.52 | −0.65 | 0.68 | MIT |
| Stable Audio Open VAE | 64-d @ 21.5 Hz | 0.38 | −2.2 | +31 | 0.43 | −0.43 | 0.51 | Stability Community |
| EAR VAE2 | 128-d @ 25 Hz | 0.53 | −1.7 | −106 | 0.92 | −0.07 | 0.49 | Apache 2.0 |
| SAME-S | 256-d @ 10.8 Hz | 0.76 | +1.9 | +18 | 0.55 | −0.76 | 0.44 | Stability Community |
| **SAME-L** | 256-d @ 10.8 Hz | 0.73 | −0.8 | **+6** | 0.64 | −1.10 | **0.02** | Stability Community |

By ear SAME-L is the most faithful, and the metrics agree once MR-STFT is split up. 98% of the bins sit
more than 50 dB below the peak, and SAME-L's noise floor there differs:

| | spectral convergence | log-mag L1, bins within 50 dB of peak | log-mag L1, quieter bins |
|---|---|---|---|
| DAC | 0.13 | 0.30 | 0.94 |
| SAO VAE | 0.16 | 0.42 | 0.88 |
| SAME-L | **0.07** | **0.26** | 1.82 |

- DAC without RVQ is worse: the decoder was trained on quantised latents.
- SAME-L's envelope error is 0.04 / 0.08 dB in the low and mid registers. Its weak spot is the treble,
  where notes decay too fast (−2.6 dB/s) with an envelope error of 1.4 dB.
- `mrstft` as defined (floor −100 dB) penalises an inaudible noise floor, so a floor-limited variant is
  needed before comparing SAME-based models.

**Decision:** move the adapter to SAME-L latents. Then retry the pitch loss there.

