# Multi-anchor instruments - future work

**Status:** deferred. The priority is improving the **one-note** model first, because the first
multi-anchor measurement (below) shows multi-anchor gains depend on that same fix. Only the evaluation
mode exists today (`scripts/evaluate_adapter.py --anchors`).

## Scenario

A user walks into a pub, records a few notes of the piano (say C1, C2, C3, C4), and wants a full
88-key instrument. Several real notes turn most of the keyboard into **interpolation between known
points** instead of extrapolation from one, so it should be easier than the one-note case. This plan
covers what it takes to get there.

## What exists today: evaluation only

```bash
python scripts/evaluate_adapter.py --checkpoint <ckpt> --pianos German_Concert_for_salmon \
    --anchors 24 36 48 60          # "record" C1 C2 C3 C4; every other key is generated
```

| System | Rendering |
|---|---|
| `resample@nearest` | stretch the nearest anchor (what a sampler does with N samples) |
| `model@nearest:<ckpt>` | adapter translation from the nearest anchor |
| `model@blend:<ckpt>` | between two anchors: translate from both, mix the two same-pitch latents by inverse distance (outside the anchor range = nearest) |
| `codec_ceiling` | DAC round trip of the real note |

The interval tables become **distance to the nearest anchor**, which shows how far apart anchors can be
before quality drops. No retraining is involved.

### First measurement (2026-11-27)

`checkpoints/dac_adapter/best_model.pt` (trained on all pianos, so optimistic), German Concert v80,
anchors C1–C4 (`output/eval/anchors_c1-c4_current_best/`):

| distance to anchor | resample envelope dB | model envelope dB | resample wrong-note | model wrong-note |
|---|---|---|---|---|
| 1–2 st | 1.2 | 7.5 | 0% | 0% |
| 3–7 st | 1.7 | 9.1 | 0% | 0% |
| 13–24 st | 18.9 | 12.2 | 0% (8% octave) | 0% |
| 25+ st | 18.0 | 6.8 | 38% | 0% |

- **Blending ≈ nearest** (identical to two decimals). The current model produces nearly the same latent
  for a target pitch whichever anchor it starts from: the "one template per target pitch" behaviour also
  seen in the one-note eval (`docs/EVAL_HARNESS_SPEC.md` §10). **With the current model, extra
  recordings add nothing.** The output must depend on its source before multi-anchor can help. That is
  the same fix the one-note model needs, which is why one-note work comes first.
- Near an anchor, resampling has a far better envelope than the model. Far from the anchors it breaks down
  (wrong notes, brightness off by over an octave), while the model stays in tune.

## Roadmap (when this is picked up)

### Step 1 - Routing (inference only)
1. Recorded keys use the real recording.
2. Keys ±1–2 semitones from an anchor use resampling (better envelope, per the table above).
3. Other keys use the adapter from the nearest anchor, or a blend of the two bracketing anchors once the
   model is source-dependent. Blend **latents at the target pitch**, never audio: two same-pitch
   waveforms with different phase comb-filter.
4. Re-measure with `--anchors` to choose the resample/model crossover distance.

### Step 2 - Multi-reference model (training)
Condition the injector on **all** recordings, not just one:

```
recordings (z_k, midi_k), k = 1..K
  → shared encoder → per-recording embedding (pooled latent ⊕ pitch embedding)
  → attention with the target pitch as query  → context vector
nearest recording → PitchInjector(FiLM cond = src ⊕ tgt ⊕ context) → z_target
```

- The nearest recording supplies frame-level material. The context describes how *this* piano's
  brightness, decay and attack change across its range.
- **No new data is needed:** sample K ∈ {1..4} random references plus one target from the same
  (piano, velocity) group. Training with random K gives one model that handles 1..N notes.
- Small change: the context is appended to the existing FiLM conditioning, so training can start from
  current weights.
- Evaluate with `--anchors`, against Step 1.

### Step 3 - Real-world recordings (the pub)

| Issue | Plan |
|---|---|
| Out-of-tune piano, and anchors disagree with each other | Measure each anchor's true pitch in cents (the harness already does) and pass the real pitch. Option to keep the piano's character (interpolate measured detune across keys) or retune. |
| Uneven dynamics between takes | Loudness-match anchors and estimate velocity. Training data is peak-normalised, so the model can't fix this. |
| Room reverb, noise, chatter | Training data is dry VST, so augment it with room impulse responses and noise. Denoise and onset-align inputs. |
| Anchors clustered in one register | C1–C4 leaves four octaves to extrapolation. Recommend spread anchors (e.g. C1 C3 C5 C7, about every major 6th). The app can suggest which notes to record, and `--anchors` quantifies the spacing. |

### Related
Multiple *velocities* are the same problem along a different axis: anchors at several velocities,
conditioned the same way.
