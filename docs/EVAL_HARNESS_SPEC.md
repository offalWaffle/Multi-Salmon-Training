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
| `octave_error` | pYIN median f0 (16 kHz, search 1/2.2×–2.2× target) differs > 600 cents from the reference's | Octave slip |
| `mrstft` | mean over FFT 512/1024/2048/4096 of spectral convergence + log-magnitude L1 (floor −100 dB re peak) | Overall spectral distance |
| `hf_ratio_err_db` | difference in energy share above 4 kHz | Low-pass blur (negative = duller) |
| `centroid_err_cents` | energy-weighted mean spectral centroid ratio | Brightness |
| `envelope_err_db` | mean \|Δ\| of frame-RMS dB (2048/512) over frames within 60 dB of the reference peak | Attack/decay shape |
| `decay_rate_err_db_s` | difference in the linear dB-vs-time slope fitted from peak + 0.1 s | Dies too fast (−) or rings / buzzes (+) |
| `level_err_db` | raw RMS ratio before level matching | Loudness across the keyboard |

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

**Next:** resample-then-correct, and an adversarial loss, measured against the held-out numbers.
