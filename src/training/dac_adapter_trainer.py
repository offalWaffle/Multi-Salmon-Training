"""
DAC Pitch Adapter Trainer.

Loss: per-frame cosine direction + log-magnitude
  - direction_loss = mean over (B, T) of (1 - cos_sim(z_mod, z_tgt) along channel)
  - magnitude_loss = L1(log|z_mod|, log|z_tgt|) per frame
  - recon_loss     = direction_loss + magnitude_loss_weight * magnitude_loss
  Replaces flat L1, which under-weights low-energy tail frames (their absolute
  error is small even when their direction is wrong) and caused a learned bias
  delta to show up as a fixed tonal "buzz" in decay regions.

Pairs share instrument + velocity; only pitch differs (or src == tgt for the
identity-pair subset). No adversarial loss. The codec (DAC or SAME, see
src/models/codecs.py) is frozen; its decoder is in the gradient path only for the
optional audio-domain terms (stft_loss_weight / pitch_stability_weight).
"""

import math

import torch
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm

from ..models.dac_pitch_adapter import DACPitchAdapter


def _recon_loss(z_modified, z_target, magnitude_weight=0.1, tail_weighting=False, eps=1e-6):
    """Per-frame cosine direction + log-magnitude loss.

    With tail_weighting=False, applies equal gradient pressure across frames
    regardless of magnitude. With tail_weighting=True, each frame's direction
    term is weighted by the target's latent magnitude: near-silent decay frames
    have an ill-defined direction (a ~zero vector points nowhere), so matching
    their "direction" just fits noise and decodes as tonal buzz. Down-weighting
    them lets the magnitude term drive those frames to ~zero (correct silence)
    instead.
    """
    cos_sim = F.cosine_similarity(z_modified, z_target, dim=1)   # [B, T]
    per_frame_dir = 1.0 - cos_sim                                # [B, T]
    mag_mod = z_modified.norm(dim=1)                             # [B, T]
    mag_tgt = z_target.norm(dim=1)
    if tail_weighting:
        # Normalise weights to mean ~1 so the loss scale stays comparable to the
        # unweighted version (and to the magnitude term).
        w = mag_tgt.detach()
        w = w / (w.mean() + eps)
        direction_loss = (w * per_frame_dir).mean()
    else:
        direction_loss = per_frame_dir.mean()
    magnitude_loss = F.l1_loss(torch.log(mag_mod + eps),
                               torch.log(mag_tgt + eps))
    recon = direction_loss + magnitude_weight * magnitude_loss
    return recon, direction_loss, magnitude_loss


def _multires_stft_loss(pred_audio, tgt_audio, fft_sizes=(512, 1024, 2048), eps=1e-7, weights=None):
    """Multi-resolution STFT loss: spectral convergence + log-magnitude L1.

    Operates on decoded audio, so it penalises the high-frequency spectral
    detail that the latent-space cosine/magnitude loss is blind to — the cure
    for the regression-to-the-mean low-pass blur in translated notes.

    Args:
        pred_audio, tgt_audio: [N, samples] or [N, 1, samples]
        weights: optional weight per FFT size; the result is the weighted mean,
            so the overall scale stays that of the plain mean (None = equal).
    """
    if pred_audio.dim() == 3:
        pred_audio = pred_audio.squeeze(1)
        tgt_audio  = tgt_audio.squeeze(1)

    if weights is None:
        weights = [1.0] * len(fft_sizes)
    assert len(weights) == len(fft_sizes), 'one weight per FFT size'
    total = 0.0
    for n_fft, w_k in zip(fft_sizes, weights):
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=pred_audio.device)
        S_pred = torch.stft(pred_audio, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                            window=win, return_complex=True).abs()
        S_tgt  = torch.stft(tgt_audio,  n_fft=n_fft, hop_length=hop, win_length=n_fft,
                            window=win, return_complex=True).abs()
        spectral_conv = torch.norm(S_tgt - S_pred, p='fro') / (torch.norm(S_tgt, p='fro') + eps)
        log_mag       = F.l1_loss(torch.log(S_pred + eps), torch.log(S_tgt + eps))
        total = total + w_k * (spectral_conv + log_mag)
    return total / sum(weights)


def _tail_stft_loss(pred_audio, tgt_audio, fft_sizes=(512, 1024, 2048), weights=None,
                    frame_floor_db=50.0, clip_floor_db=60.0, eps=1e-7):
    """Multi-res STFT loss with every frame judged against its own level.

    The plain loss (_multires_stft_loss) is a global spectral convergence plus a
    log-magnitude L1 floored at an absolute eps, so the loud attack dominates it
    and a decaying tail 30-60 dB down gets almost no gradient; SAME-L adapters
    were left with +28 dB of noise between partials in the tail. Here, per frame:
      - spectral convergence ||S_t - P_t|| / ||S_t||, and
      - log-magnitude L1 (log10 units) with both spectra floored at that frame's
        target peak - frame_floor_db (bins below it in both cost nothing),
    averaged over frames whose target level is within clip_floor_db of the clip's
    loudest frame, so the near-silence after the damper doesn't take over.
    Floors come from the target only, so the prediction can't move them.
    Mirrors the tail_spectral_err eval metric.
    """
    if pred_audio.dim() == 3:
        pred_audio, tgt_audio = pred_audio.squeeze(1), tgt_audio.squeeze(1)
    if weights is None:
        weights = [1.0] * len(fft_sizes)
    total = 0.0
    for n_fft, w_k in zip(fft_sizes, weights):
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=pred_audio.device)
        P = torch.stft(pred_audio.float(), n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        S = torch.stft(tgt_audio.float(), n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        # [N, bins, frames]
        e_t = (S ** 2).sum(1)                                            # target frame energy
        e_db = 10 * torch.log10(e_t + eps)
        valid = (e_db > e_db.amax(-1, keepdim=True) - clip_floor_db).float()   # [N, frames]
        sc = torch.sqrt(((S - P) ** 2).sum(1) + eps) / torch.sqrt(e_t + eps)
        lp, lt = 20 * torch.log10(P + eps), 20 * torch.log10(S + eps)
        fl = (lt.amax(1, keepdim=True) - frame_floor_db).detach()        # per-frame floor, from target
        active = ((lt > fl) | (lp > fl)).float()
        err = (torch.maximum(lp, fl) - torch.maximum(lt, fl)).abs() / 20.0
        lm = (err * active).sum(1) / active.sum(1).clamp_min(1.0)         # [N, frames]
        per_frame = sc.clamp_max(10.0) + lm                               # cap a single wild frame
        total = total + w_k * (per_frame * valid).sum() / valid.sum().clamp_min(1.0)
    return total / sum(weights)


def _envelope_loss(pred_audio, tgt_audio, frame=1024, hop=256, clip_floor_db=60.0, eps=1e-7):
    """L1 between dB loudness envelopes (log10 units), over frames within
    clip_floor_db of the target's loudest frame. Penalises level errors and
    frame-rate pumping in the decay (SAME-L latents are 10.8 Hz)."""
    if pred_audio.dim() == 3:
        pred_audio, tgt_audio = pred_audio.squeeze(1), tgt_audio.squeeze(1)
    def env(x):
        f = x.float().unfold(-1, frame, hop)                              # [N, frames, frame]
        return 10 * torch.log10((f ** 2).mean(-1) + eps)
    ep, et = env(pred_audio), env(tgt_audio)
    valid = (et > et.amax(-1, keepdim=True) - clip_floor_db).float()
    return ((ep - et).abs() / 20.0 * valid).sum() / valid.sum().clamp_min(1.0)


def _partial_pitch_loss(pred_audio, tgt_audio, tgt_midi, sr=44100, max_partials=10,
                        fmax=6000.0, floor_db=30.0, hop=256, scale_cents=10.0, eps=1e-8):
    """Frame-by-frame pitch-stability loss (differentiable).

    The magnitude STFT loss can't see a few cents of pitch drift (its bins are
    20-80 Hz wide), so it lets the adapter's warble through; see the
    pitch_wobble_cents metric. For each strong partial of the target (located
    in its time-averaged spectrum, so piano stretch is handled) this takes a
    power-weighted frequency within +-2 bins per frame, for prediction and
    target alike, and penalises the cents gap, weighted by the target
    partial's power. Penalises drift and constant detuning alike, but the
    adapter's tuning is already ~0.5 cents, so in practice it is the warble.

    FFT size scales with the note (>= 6 bins between partials, 2048-8192).
    Returns a scalar ~ mean |cents gap| / scale_cents (smooth L1, beta 0.2).
    """
    total, count = pred_audio.new_zeros(()), 0
    for i in range(pred_audio.shape[0]):
        f0 = 440.0 * 2 ** ((float(tgt_midi[i]) - 69) / 12)
        n_fft = int(min(8192, max(2048, 2 ** math.ceil(math.log2(6 * sr / f0)))))
        if pred_audio.shape[-1] < n_fft + 4 * hop:
            continue
        win = torch.hann_window(n_fft, device=pred_audio.device)
        spec = lambda x: torch.stft(x.float(), n_fft=n_fft, hop_length=hop, window=win,
                                    center=False, return_complex=True).abs() ** 2   # [bins, frames]
        Pp, Pt = spec(pred_audio[i]), spec(tgt_audio[i]).detach()
        avg = Pt.mean(dim=1)
        binhz = sr / n_fft
        bins = []
        for k in range(1, max_partials + 1):
            fk = k * f0
            if fk > min(fmax, 0.45 * sr):
                break
            half = min(0.03, 0.4 / k) * fk
            lo, hi = max(2, int((fk - half) / binhz)), min(len(avg) - 3, int(math.ceil((fk + half) / binhz)))
            if hi > lo:
                bins.append(lo + int(torch.argmax(avg[lo:hi + 1])))
        if not bins:
            continue
        strongest = max(float(avg[b]) for b in bins)
        bins = [b for b in bins if float(avg[b]) > strongest * 10 ** (-floor_db / 10)]
        idx = torch.tensor([[b + j for j in range(-2, 3)] for b in bins], device=pred_audio.device)  # [K, 5]
        fr = idx.float() * binhz                                                   # [K, 5]

        def centroid(P):
            band = P[idx]                                                          # [K, 5, frames]
            return (band * fr[..., None]).sum(1) / (band.sum(1) + eps), band.sum(1)
        fp, _ = centroid(Pp)
        ft, wt = centroid(Pt)
        gap = 1200 * torch.log2((fp + eps) / (ft + eps)) / scale_cents             # [K, frames]
        w = wt / (wt.sum() + eps)
        total = total + (F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction='none', beta=0.2) * w).sum()
        count += 1
    return total / max(1, count)


class DivergenceGuard:
    """Stops a run whose loss has blown up and is not coming back.

    Tracks a slow EMA of a loss (the STFT term). A step is "high" when the loss
    exceeds ratio x the EMA; the EMA is frozen during a high streak so the
    blow-up cannot raise its own baseline. patience consecutive high steps ->
    diverged. onset_step is the first step of that streak: checkpoints saved
    from then on are suspect. Experiment 7 went from STFT ~1.0 to 3.7 in 5 steps
    and never recovered; single-batch spikes recover within a step or two.
    """

    def __init__(self, ratio=2.0, patience=50, ema=0.01, warmup=200):
        self.ratio, self.patience, self.alpha, self.warmup = ratio, patience, ema, warmup
        self.avg, self.n, self.streak, self.onset_step = None, 0, 0, None

    def update(self, value, step):
        """Feed one loss value; True once the run has diverged."""
        if not math.isfinite(value):
            value = float('inf')
        self.n += 1
        if self.avg is None:
            self.avg = value
            return False
        if self.n > self.warmup and value > self.ratio * self.avg:
            if self.streak == 0:
                self.onset_step = step
            self.streak += 1
            return self.streak >= self.patience
        self.streak, self.onset_step = 0, None
        self.avg += self.alpha * (value - self.avg)
        return False


class TrainingDiverged(RuntimeError):
    pass


class DACAdapterTrainer:
    def __init__(self, config, dac_model, device='mps'):
        self.config = config
        self.device = device

        model_cfg = config['model']
        self.adapter = DACPitchAdapter(
            dac_model=dac_model,
            inner_dim=model_cfg['inner_dim'],
            num_residual_blocks=model_cfg['num_residual_blocks'],
            pitch_embed_dim=model_cfg['pitch_embed_dim'],
            dac_latent_dim=model_cfg['dac_latent_dim'],
            dilations=model_cfg.get('dilations'),
        ).to(device)

        train_cfg = config['training']
        self.optimizer = optim.Adam(
            self.adapter.adapter_parameters(),
            lr=train_cfg['learning_rate'],
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=train_cfg['num_epochs'],
            eta_min=train_cfg.get('min_lr', 1e-6),
        )

        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.gradient_clip     = train_cfg.get('gradient_clip', 1.0)
        self.probe_weight      = train_cfg.get('pitch_probe_weight', 0.1)
        self.magnitude_weight  = train_cfg.get('magnitude_loss_weight', 0.1)
        self.stft_weight       = train_cfg.get('stft_loss_weight', 0.0)      # 0 = off
        self.stft_subbatch     = train_cfg.get('stft_decode_subbatch', 4)    # samples decoded/step
        # FFT sizes of the multi-res STFT loss. 4096/8192 resolve the bass partials
        # (27-60 Hz apart), which 512-2048 (21-86 Hz bins) smear together.
        self.stft_fft_sizes    = tuple(train_cfg.get('stft_fft_sizes', (512, 1024, 2048)))
        # Optional weight per FFT size (weighted mean): >1 on 4096/8192 leans the
        # loss toward the bass, where the long FFTs are the only ones resolving partials.
        self.stft_fft_weights  = train_cfg.get('stft_fft_weights', None)
        # Tail-aware audio terms, added to the STFT term (see _tail_stft_loss and
        # _envelope_loss). 0 = off.
        self.tail_stft_weight  = train_cfg.get('tail_stft_weight', 0.0)
        self.envelope_weight   = train_cfg.get('envelope_loss_weight', 0.0)
        # Pitch-stability loss on the same decoded window (see _partial_pitch_loss)
        self.pitch_weight      = train_cfg.get('pitch_stability_weight', 0.0)  # 0 = off
        self.audio_terms       = self.stft_weight > 0 or self.pitch_weight > 0
        self.tail_weighting    = train_cfg.get('direction_tail_weighting', False)
        # Cheap STFT loss: decode only a random window of the predicted latent
        # (plus context frames so the window matches a full decode to ~0.1%),
        # compare against target audio decoded once and cached. None = decode
        # the full crop and the target every step (original behaviour).
        self.stft_window_s     = train_cfg.get('stft_window_s', None)
        self.stft_context      = train_cfg.get('stft_context_frames', 8)
        self.stft_every        = max(1, train_cfg.get('stft_every_n_steps', 1))
        self.stft_cache_target = train_cfg.get('stft_cache_target', True)
        self._tgt_audio_cache  = {}     # id(dataset) -> [N, samples] fp16 on device
        self.midi_offset       = config.get('midi_offset', 21)  # MIDI 21 = class 0
        # Random crop length: each training batch is cut to a random length
        # between random_crop_min_s and the full crop (start kept at the onset),
        # so the adapter can't rely on one fixed window length. A model trained
        # only on 43-frame SAME-L crops collapsed when fed 21 (78% octave errors).
        # None = off. Validation always uses the full crop.
        self.random_crop_min_s = train_cfg.get('random_crop_min_s', None)
        # Cosine LR per step instead of per epoch. Per epoch, a 1-epoch run never
        # decays at all (experiment 7 ran at its peak LR throughout).
        self.lr_per_step       = train_cfg.get('lr_schedule_per_step', False)
        # Stop the run when the STFT loss blows up (see DivergenceGuard). None = off.
        g = train_cfg.get('divergence_guard')
        self.guard             = DivergenceGuard(**g) if g else None
        # Mid-epoch checkpoints (checkpoint_step_<N>.pt). 0 = off.
        self.save_every_steps  = config.get('checkpoint', {}).get('save_every_n_steps', 0)

        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints/dac_adapter'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(config.get('log_dir', 'logs/dac_adapter'))
        self.log_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # STFT loss helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _target_audio(self, dataset):
        """Decode every (cropped) latent of `dataset` once; cached per dataset."""
        key = id(dataset)
        if key not in self._tgt_audio_cache:
            n = dataset.num_latents
            print(f"Caching decoded target audio for {n} latents ...")
            chunks = []
            for i in tqdm(range(0, n, 8), desc="target audio cache"):
                z = torch.stack([dataset.cropped_latent(j) for j in range(i, min(n, i + 8))]).to(self.device)
                chunks.append(self.adapter.dac.decode(z)[:, 0].half())
            self._tgt_audio_cache[key] = torch.cat(chunks)
        return self._tgt_audio_cache[key]

    def _stft_term(self, z_modified, tgt_latent, tgt_idx, dataset, start=None, tgt_midi=None):
        """Audio-domain losses on the first stft_subbatch items of the batch.

        Returns (multi-res STFT loss, pitch-stability loss); a term whose weight
        is 0 comes back as a zero tensor.
        """
        n = min(self.stft_subbatch, z_modified.shape[0])
        T = z_modified.shape[-1]
        codec = self.adapter.dac
        hop = codec.hop
        if self.stft_window_s is None:
            a, w = 0, T
            pred = codec.decode(z_modified[:n])[:, 0]
        else:
            w = min(T, max(1, int(round(self.stft_window_s * codec.sample_rate / hop))))
            a = int(torch.randint(0, T - w + 1, ()).item()) if start is None else min(start, T - w)
            lo, hi = max(0, a - self.stft_context), min(T, a + w + self.stft_context)
            pred = codec.decode(z_modified[:n, :, lo:hi])[:, 0]
            off = (a - lo) * hop
            pred = pred[:, off:off + w * hop]
        if self.stft_cache_target and tgt_idx is not None and hasattr(dataset, 'num_latents'):
            tgt = self._target_audio(dataset)[tgt_idx[:n].to(self.device)].float()[:, a * hop:(a + w) * hop]
        else:
            with torch.no_grad():
                tgt = codec.decode(tgt_latent[:n])[:, 0][:, a * hop:(a + w) * hop]
        zero = pred.new_zeros(())
        stft = _multires_stft_loss(pred, tgt, self.stft_fft_sizes, weights=self.stft_fft_weights) if self.stft_weight > 0 else zero
        if self.stft_weight > 0 and self.tail_stft_weight > 0:
            stft = stft + self.tail_stft_weight * _tail_stft_loss(pred, tgt, self.stft_fft_sizes,
                                                                  weights=self.stft_fft_weights)
        if self.stft_weight > 0 and self.envelope_weight > 0:
            stft = stft + self.envelope_weight * _envelope_loss(pred, tgt)
        pitch = (_partial_pitch_loss(pred, tgt, tgt_midi[:n], sr=codec.sample_rate)
                 if self.pitch_weight > 0 and tgt_midi is not None else zero)
        return stft, pitch

    # ------------------------------------------------------------------
    # Training epoch
    # ------------------------------------------------------------------

    def train_epoch(self, train_loader):
        self.adapter.train()

        total_loss       = 0.0
        total_recon_loss = 0.0
        total_dir_loss   = 0.0
        total_mag_loss   = 0.0
        total_probe_loss = 0.0
        total_stft_loss  = 0.0
        total_pitch_loss = 0.0
        num_batches      = 0
        stft_steps       = 0
        src_correct      = 0   # tracked but not printed; used to confirm src suppression

        pbar = tqdm(train_loader, desc=f"Epoch {self.epoch}")

        for batch_idx, batch in enumerate(pbar):
            src_latent = batch['src_latent'].to(self.device)  # [B, 1024, T]
            src_midi   = batch['src_midi'].to(self.device)    # [B]
            tgt_latent = batch['tgt_latent'].to(self.device)  # [B, 1024, T]
            tgt_midi   = batch['tgt_midi'].to(self.device)    # [B]

            if not torch.isfinite(src_latent).all() or not torch.isfinite(tgt_latent).all():
                print(f"\n[skip] NaN/Inf in latent at batch {batch_idx}")
                continue

            if self.random_crop_min_s:
                T = src_latent.shape[-1]
                codec = self.adapter.dac
                lo = min(T, max(1, int(self.random_crop_min_s * codec.sample_rate / codec.hop)))
                L = int(torch.randint(lo, T + 1, ()).item())
                src_latent, tgt_latent = src_latent[..., :L], tgt_latent[..., :L]

            # Stripper stays near-identity (no gradient source)
            with torch.no_grad():
                z_timbre, _ = self.adapter.stripper(src_latent)

            z_modified = self.adapter.injector(z_timbre, src_midi, tgt_midi)

            recon_loss, direction_loss, magnitude_loss = _recon_loss(
                z_modified, tgt_latent.detach(), magnitude_weight=self.magnitude_weight,
                tail_weighting=self.tail_weighting,
            )

            # Multi-resolution STFT loss on a decoded sub-batch (and, with
            # stft_window_s, a random time window). The decoded target latent
            # is the reference: the best a latent adapter can sound.
            do_stft = self.audio_terms and self.global_step % self.stft_every == 0
            if do_stft:
                stft_loss, pitch_loss = self._stft_term(z_modified, tgt_latent, batch.get('tgt_idx'),
                                                        train_loader.dataset, tgt_midi=tgt_midi)
                stft_steps += 1
            else:
                stft_loss = pitch_loss = torch.zeros((), device=self.device)

            # Pitch probe — two signals:
            #   (a) target probe:       z_modified must predict tgt_midi  [pull toward target]
            #   (b) source suppression: minimise p(src_class) directly — bounded [0,1], stable grads
            tgt_class    = (tgt_midi - self.midi_offset).long()   # [B], range 0–87
            src_class    = (src_midi - self.midi_offset).long()   # [B], range 0–87
            probe_logits = self.adapter.probe(z_modified)         # [B, 88]
            tgt_probe_loss = F.cross_entropy(probe_logits, tgt_class)
            # Source suppression: directly minimise probability mass on src_class
            src_probs      = torch.softmax(probe_logits, dim=-1)
            src_probe_loss = src_probs.gather(1, src_class.unsqueeze(1)).squeeze(1).mean()
            probe_loss = tgt_probe_loss + 0.5 * src_probe_loss

            loss = (recon_loss + self.probe_weight * probe_loss + self.stft_weight * stft_loss
                    + self.pitch_weight * pitch_loss)

            if not torch.isfinite(loss):
                print(f"\n[NaN] batch {batch_idx} loss={loss.item():.4f}")
                self.optimizer.zero_grad()
                continue

            self.optimizer.zero_grad()
            loss.backward()

            if self.gradient_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.adapter.adapter_parameters(), self.gradient_clip
                )
                if not torch.isfinite(grad_norm):
                    print(f"\n[skip] Inf/NaN grad norm at batch {batch_idx}")
                    self.optimizer.zero_grad()
                    continue

            self.optimizer.step()
            if self.lr_per_step:
                self.scheduler.step()

            if self.guard is not None and do_stft and self.guard.update(stft_loss.item(), self.global_step):
                self._on_divergence()

            total_loss       += loss.item()
            total_recon_loss += recon_loss.item()
            total_dir_loss   += direction_loss.item()
            total_mag_loss   += magnitude_loss.item()
            total_probe_loss += probe_loss.item()
            total_stft_loss  += stft_loss.item()
            total_pitch_loss += pitch_loss.item()
            num_batches      += 1

            pbar.set_postfix({
                'dir':   f'{direction_loss.item():.4f}',
                'mag':   f'{magnitude_loss.item():.4f}',
                'stft':  f'{stft_loss.item():.4f}',
                'pitch': f'{pitch_loss.item():.4f}',
            })
            self.global_step += 1
            if self.save_every_steps and self.global_step % self.save_every_steps == 0:
                self.save_checkpoint(f'checkpoint_step_{self.global_step}.pt')
            self._log_step({
                'train/loss':           loss.item(),
                'train/recon_loss':     recon_loss.item(),
                'train/direction_loss': direction_loss.item(),
                'train/magnitude_loss': magnitude_loss.item(),
                'train/probe_loss':     probe_loss.item(),
                'train/tgt_probe_loss': tgt_probe_loss.item(),
                'train/src_probe_loss': src_probe_loss.item(),
                'train/stft_loss':      stft_loss.item(),
                'train/pitch_loss':     pitch_loss.item(),
                'train/lr':             self.optimizer.param_groups[0]['lr'],
            })

        if num_batches == 0:
            return {'loss': float('nan'), 'recon_loss': float('nan'),
                    'direction_loss': float('nan'), 'magnitude_loss': float('nan'),
                    'probe_loss': float('nan'), 'stft_loss': float('nan'), 'pitch_loss': float('nan')}
        return {
            'loss':           total_loss       / num_batches,
            'recon_loss':     total_recon_loss / num_batches,
            'direction_loss': total_dir_loss   / num_batches,
            'magnitude_loss': total_mag_loss   / num_batches,
            'probe_loss':     total_probe_loss / num_batches,
            'stft_loss':      total_stft_loss  / max(1, stft_steps),
            'pitch_loss':     total_pitch_loss / max(1, stft_steps),
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def validate(self, val_loader):
        self.adapter.eval()

        total_loss       = 0.0
        total_recon_loss = 0.0
        total_dir_loss   = 0.0
        total_mag_loss   = 0.0
        total_probe_loss = 0.0
        total_stft_loss  = 0.0
        total_pitch_loss = 0.0
        correct          = 0
        src_correct      = 0
        total_samples    = 0
        num_batches      = 0

        for batch in tqdm(val_loader, desc="Validation"):
            src_latent = batch['src_latent'].to(self.device)
            src_midi   = batch['src_midi'].to(self.device)
            tgt_latent = batch['tgt_latent'].to(self.device)
            tgt_midi   = batch['tgt_midi'].to(self.device)

            z_timbre, _  = self.adapter.stripper(src_latent)
            z_modified   = self.adapter.injector(z_timbre, src_midi, tgt_midi)
            recon_loss, direction_loss, magnitude_loss = _recon_loss(
                z_modified, tgt_latent, magnitude_weight=self.magnitude_weight,
                tail_weighting=self.tail_weighting,
            )

            if self.audio_terms:
                # deterministic window per batch so val numbers are comparable
                stft_loss, pitch_loss = self._stft_term(z_modified, tgt_latent, batch.get('tgt_idx'),
                                                        val_loader.dataset,
                                                        start=(num_batches * 37) % tgt_latent.shape[-1],
                                                        tgt_midi=tgt_midi)
            else:
                stft_loss = pitch_loss = torch.zeros((), device=self.device)

            tgt_class      = (tgt_midi - self.midi_offset).long()
            src_class      = (src_midi - self.midi_offset).long()
            probe_logits   = self.adapter.probe(z_modified)
            tgt_probe_loss = F.cross_entropy(probe_logits, tgt_class)
            src_probs      = torch.softmax(probe_logits, dim=-1)
            src_probe_loss = src_probs.gather(1, src_class.unsqueeze(1)).squeeze(1).mean()
            probe_loss     = tgt_probe_loss + 0.5 * src_probe_loss
            loss           = (recon_loss + self.probe_weight * probe_loss + self.stft_weight * stft_loss
                              + self.pitch_weight * pitch_loss)

            if not torch.isfinite(loss):
                continue

            # Probe accuracy: target (want high) and source (want low = suppressed)
            preds          = probe_logits.argmax(dim=-1)
            correct        += (preds == tgt_class).sum().item()
            src_correct    += (preds == src_class).sum().item()
            total_samples  += tgt_class.shape[0]

            total_loss       += loss.item()
            total_recon_loss += recon_loss.item()
            total_dir_loss   += direction_loss.item()
            total_mag_loss   += magnitude_loss.item()
            total_probe_loss += probe_loss.item()
            total_stft_loss  += stft_loss.item()
            total_pitch_loss += pitch_loss.item()
            num_batches      += 1

        if num_batches == 0:
            return {'loss': float('nan'), 'recon_loss': float('nan'),
                    'direction_loss': float('nan'), 'magnitude_loss': float('nan'),
                    'probe_loss': float('nan'), 'stft_loss': float('nan'), 'pitch_loss': float('nan'),
                    'probe_acc': 0.0, 'src_probe_acc': 0.0}
        return {
            'loss':           total_loss       / num_batches,
            'recon_loss':     total_recon_loss / num_batches,
            'direction_loss': total_dir_loss   / num_batches,
            'magnitude_loss': total_mag_loss   / num_batches,
            'probe_loss':     total_probe_loss / num_batches,
            'stft_loss':      total_stft_loss  / num_batches,
            'pitch_loss':     total_pitch_loss / num_batches,
            'probe_acc':      correct     / max(1, total_samples),
            'src_probe_acc':  src_correct / max(1, total_samples),
        }

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def train(self, train_loader, val_loader, num_epochs):
        if self.device == 'mps':
            torch.mps.empty_cache()

        save_every    = self.config.get('checkpoint', {}).get('save_every_n_epochs', 10)
        adapter_params = sum(p.numel() for p in self.adapter.adapter_parameters())

        print(f"\n{'='*70}")
        print("DAC Pitch Adapter Training  [cosine direction + log-magnitude]")
        print(f"{'='*70}")
        print(f"Device: {self.device}  |  Epochs: {num_epochs}  |  Params: {adapter_params:,}")
        print(f"Magnitude weight: {self.magnitude_weight}")
        print(f"{'='*70}\n")

        if self.lr_per_step:
            tc = self.config['training']
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=num_epochs * len(train_loader), eta_min=tc.get('min_lr', 1e-6))

        start_epoch = self.epoch
        for epoch in range(start_epoch, start_epoch + num_epochs):
            self.epoch = epoch

            train_losses = self.train_epoch(train_loader)
            val_losses   = self.validate(val_loader)

            print(
                f"\nEpoch {epoch} | "
                f"train={train_losses['loss']:.4f} "
                f"(dir={train_losses['direction_loss']:.4f} "
                f"mag={train_losses['magnitude_loss']:.4f} "
                f"stft={train_losses['stft_loss']:.4f} "
                f"pitch={train_losses['pitch_loss']:.4f} "
                f"probe={train_losses['probe_loss']:.4f}) | "
                f"val={val_losses['loss']:.4f} "
                f"(dir={val_losses['direction_loss']:.4f} "
                f"mag={val_losses['magnitude_loss']:.4f} "
                f"stft={val_losses['stft_loss']:.4f} "
                f"pitch={val_losses['pitch_loss']:.4f} "
                f"tgt_acc={val_losses['probe_acc']*100:.1f}% "
                f"src_acc={val_losses['src_probe_acc']*100:.1f}%)"
            )

            if not self.lr_per_step:
                self.scheduler.step()

            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt')

            if val_losses['loss'] < self.best_val_loss:
                self.best_val_loss = val_losses['loss']
                self.save_checkpoint('best_model.pt')
                print(f"  ✓ New best (val={val_losses['loss']:.4f})")

        self.save_checkpoint('final_model.pt')
        print(f"\nBest val loss: {self.best_val_loss:.4f}")

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _on_divergence(self):
        """Delete step checkpoints saved since the blow-up began, then stop."""
        # checkpoint_step_N holds the weights after N updates, the ones that
        # produced the loss at step index N; the drift starts a few steps before
        # the loss crosses the threshold, hence the margin.
        onset = self.guard.onset_step
        cutoff = onset - 100
        dropped = []
        for p in self.checkpoint_dir.glob('checkpoint_step_*.pt'):
            if int(p.stem.rsplit('_', 1)[1]) >= cutoff:
                p.unlink()
                dropped.append(p.name)
        print(f"\nDIVERGED at step {self.global_step}: STFT loss above "
              f"{self.guard.ratio}x its average ({self.guard.avg:.3f}) since step {onset}. "
              f"Deleted {sorted(dropped) or 'no'} checkpoints from step {cutoff} on.")
        raise TrainingDiverged(f'diverged at step {self.global_step} (onset {onset})')

    def save_checkpoint(self, filename):
        checkpoint = {
            'epoch':                self.epoch,
            'global_step':          self.global_step,
            'best_val_loss':        self.best_val_loss,
            'config':               self.config,
            'adapter_state_dict':   self.adapter.stripper.state_dict(),
            'injector_state_dict':  self.adapter.injector.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        print(f"  Checkpoint saved: {path}")

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.adapter.stripper.load_state_dict(checkpoint['adapter_state_dict'])
        self.adapter.injector.load_state_dict(checkpoint['injector_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epoch         = checkpoint['epoch'] + 1
        self.global_step   = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']

        print(f"Resumed from epoch {self.epoch} (best_val_loss={self.best_val_loss:.4f})")

    def _log_step(self, metrics):
        log_file = self.log_dir / 'training.log'
        with open(log_file, 'a') as f:
            f.write(f"Step {self.global_step}: {metrics}\n")
