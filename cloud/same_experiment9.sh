#!/usr/bin/env bash
# same_experiment9.sh - runs ON a fresh vast.ai instance, fully unattended (~3.5 h on a 4090).
# A second epoch of experiment 8 from its best (quick_same_4s_long_w768_stft4), bass-weighted:
#   same_4s_long_w768_stft5  as experiment 8 (STFT every step on 8 samples, FFT to 8192,
#                            LR 3e-5 per-step cosine, guard, checkpoint every 1000 steps)
#                            + 4096/8192 STFT terms weighted 2x (config/quick_same_4s_long_w768_stft5.yaml)
# If 8 decoded samples run out of GPU memory, it retries with 6. If the divergence guard
# stops training (exit 3), the run goes on with the checkpoints saved before the blow-up.
# Then a scan, one eval against experiment 8's best (fed and scored on 4 s) and a
# listen-set re-score:  same_exp9_4s  (judge on interpartial_excess_db, low and high)
# Syncs to B2 every 5 min and at the end. Last line of /root/mst/pipeline.out:
# PIPELINE_DONE or PIPELINE_FAILED <step>. No `set -x` (B2 key in env).
# Usage (on the instance): tmux new -d -s exp 'bash /root/same_experiment9.sh'
set -uo pipefail
source /root/.b2.env
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT="$B2_KEY_ID" RCLONE_CONFIG_B2_KEY="$B2_APP_KEY"
mkdir -p /root/mst && cd /root/mst
LOG=/root/mst/pipeline.out
SPLIT=config/splits/lopo_german_concert.json
RUN=same_4s_long_w768_stft5
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
sync_all() {
  rclone copy /root/mst/checkpoints/quick_$RUN "b2:$B2_BUCKET/checkpoints/quick_$RUN" --quiet
  rclone copy /root/mst/output/eval "b2:$B2_BUCKET/eval" --include "{same_exp9_*,scan_quick_$RUN}/**" --quiet
  rclone copy /root/mst/logs_run "b2:$B2_BUCKET/logs/same_experiment9" --quiet
  rclone copy "$LOG" "b2:$B2_BUCKET/logs/same_experiment9" --quiet
}
fail() { log "PIPELINE_FAILED $1"; sync_all; exit 1; }

# ---- 0. setup ---------------------------------------------------------------
log "step 0: setup"
command -v rclone >/dev/null || (apt-get update -qq && apt-get install -y -qq rclone unzip) >/dev/null 2>&1
command -v rclone >/dev/null || fail "rclone install"
rclone copyto "b2:$B2_BUCKET/code.tar.gz" /root/code.tar.gz && tar -xzf /root/code.tar.gz -C /root/mst || fail "code pull"
rclone copy "b2:$B2_BUCKET/vst_piano" data/vst_piano --transfers=16 --fast-list --quiet || fail "vst_piano pull"
rclone copy "b2:$B2_BUCKET/eval_raw" data/raw/synthetic/piano --transfers=16 --fast-list --quiet || fail "eval_raw pull"
log "data: $(ls data/vst_piano/train | wc -l) train + $(ls data/vst_piano/val | wc -l) val audio files, $(ls data/raw/synthetic/piano/*/*.wav | wc -l) eval WAVs"
mkdir -p logs_run
python -m venv /root/sv && . /root/sv/bin/activate
pip install -q --upgrade pip >/dev/null
pip install -q "git+https://github.com/Stability-AI/stable-audio-3" -r cloud/requirements-cloud.txt > logs_run/pip.out 2>&1 \
  || fail "pip install (see logs_run/pip.out)"
python -c "import torch, stable_audio_3, dac; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" >> "$LOG" 2>&1 \
  || fail "import check"

( while true; do sleep 300; sync_all 2>/dev/null; done ) &
SYNCER=$!
trap 'kill $SYNCER 2>/dev/null' EXIT

# ---- 1. SAME-L latents + checkpoints ------------------------------------------------
log "step 1: encode the training set with SAME-L; pull experiment 8's best"
for part in train val; do
  python scripts/precompute_dac_latents.py --codec same-l --device cuda \
      --data-dir data/vst_piano/$part --output-dir data/same_l_latents/$part \
      > logs_run/encode_$part.out 2>&1 || fail "encode $part"
done
INIT=checkpoints/quick_same_4s_long_w768_stft4/checkpoint_epoch_0.pt
PREV=$INIT
for c in "$INIT"; do rclone copyto "b2:$B2_BUCKET/$c" "$c" || fail "pull $c"; done
log "latents: $(ls data/same_l_latents/train | wc -l) train / $(ls data/same_l_latents/val | wc -l) val"

# ---- 2. fine-tune -------------------------------------------------------------------------------
CFG=config/quick_same_4s_long_w768_stft5.yaml
tr_run() { python scripts/train_dac_adapter.py --device cuda --config "$1" --split "$SPLIT" \
             --run-name "$RUN" --init-from "$INIT" > "logs_run/$RUN.out" 2>&1; }
log "step 2: $RUN (STFT every step, 8 samples, FFT 512-8192, LR 3e-5 per-step cosine, guard, FFT 4096/8192 x2, 1 epoch) from $INIT"
tr_run "$CFG"; rc=$?
if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then
  grep -q "OutOfMemory\|out of memory" "logs_run/$RUN.out" || fail "$RUN training"
  log "CUDA out of memory with 8 decoded samples - retrying with 6"
  mv "logs_run/$RUN.out" "logs_run/$RUN.oom.out"; rm -rf "checkpoints/quick_$RUN"
  sed 's/^  stft_decode_subbatch: 8.*/  stft_decode_subbatch: 6/' "$CFG" > config/_stft5_sub6.yaml
  tr_run config/_stft5_sub6.yaml; rc=$?
  [ $rc -ne 0 ] && [ $rc -ne 3 ] && fail "$RUN training (6 samples)"
fi
if [ $rc -eq 3 ]; then
  log "DIVERGED: $(grep -a '^DIVERGED' logs_run/$RUN.out | tail -1)"
  ls checkpoints/quick_$RUN/checkpoint_step_*.pt >/dev/null 2>&1 || fail "diverged before the first checkpoint"
  log "continuing with $(ls checkpoints/quick_$RUN/ | tr '\n' ' ')"
fi
log "fine-tune done: $(grep 'Best val loss' logs_run/$RUN.out | tail -1) | step checkpoints: $(ls checkpoints/quick_$RUN | grep -c step_)"
sync_all

# ---- 3. scan ---------------------------------------------------------------------------------------
log "step 3: scan"
python scripts/score_checkpoints.py checkpoints/quick_$RUN > logs_run/scan_$RUN.out 2>&1 || fail "scan"
NEW=$(python -c "import json; print(json.load(open('output/eval/scan_quick_$RUN/selection.json'))['selected'])") || fail "selection"
log "selected: $NEW"
sync_all

# ---- 4. eval + listen re-score ---------------------------------------------------------------------------
log "step 4: eval"
python scripts/evaluate_adapter.py --pianos German_Concert_for_salmon --out-dir output/eval/same_exp9_4s \
    --checkpoint "$PREV" "$NEW" --duration 4.0 > logs_run/eval_same_exp9_4s.out 2>&1 || fail "eval"
python scripts/rescore_listen.py output/eval/same_exp9_4s > logs_run/rescore_same_exp9_4s.out 2>&1 || fail "rescore"
log "eval done"
sync_all
log "PIPELINE_DONE"
