#!/usr/bin/env bash
# same_experiment6.sh - runs ON a fresh vast.ai instance, fully unattended (~4.5 h).
# Does more STFT loss cut SAME-L's treble noise between partials? One STFT-heavy
# fine-tune of the 70-epoch wide baseline (quick_same_4s_long_w768):
#   same_4s_long_w768_stft2  STFT loss every 2nd step, 2 epochs (config/quick_same_4s_long_w768_stft2.yaml)
# then a scan and one eval against experiment 5's best (quick_same_4s_long_w768_stft,
# STFT every 8th step, 3 epochs), fed and scored on 4 s, plus a listen-set re-score:
#   same_exp6_4s   (judge on high-register interpartial_excess_db)
# Syncs to B2 every 5 min and at the end. Last line of /root/mst/pipeline.out:
# PIPELINE_DONE or PIPELINE_FAILED <step>. No `set -x` (B2 key in env).
# Usage (on the instance): tmux new -d -s exp 'bash /root/same_experiment6.sh'
set -uo pipefail
source /root/.b2.env
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT="$B2_KEY_ID" RCLONE_CONFIG_B2_KEY="$B2_APP_KEY"
mkdir -p /root/mst && cd /root/mst
LOG=/root/mst/pipeline.out
SPLIT=config/splits/lopo_german_concert.json
RUN=same_4s_long_w768_stft2
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
sync_all() {
  rclone copy /root/mst/checkpoints/quick_$RUN "b2:$B2_BUCKET/checkpoints/quick_$RUN" --quiet
  rclone copy /root/mst/output/eval "b2:$B2_BUCKET/eval" --include "{same_exp6_*,scan_quick_$RUN}/**" --quiet
  rclone copy /root/mst/logs_run "b2:$B2_BUCKET/logs/same_experiment6" --quiet
  rclone copy "$LOG" "b2:$B2_BUCKET/logs/same_experiment6" --quiet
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
log "step 1: encode the training set with SAME-L; pull the w768 baseline and experiment 5's best"
for part in train val; do
  python scripts/precompute_dac_latents.py --codec same-l --device cuda \
      --data-dir data/vst_piano/$part --output-dir data/same_l_latents/$part \
      > logs_run/encode_$part.out 2>&1 || fail "encode $part"
done
INIT=checkpoints/quick_same_4s_long_w768/best_model.pt
PREV=checkpoints/quick_same_4s_long_w768_stft/best_model.pt
for c in "$INIT" "$PREV"; do rclone copyto "b2:$B2_BUCKET/$c" "$c" || fail "pull $c"; done
log "latents: $(ls data/same_l_latents/train | wc -l) train / $(ls data/same_l_latents/val | wc -l) val"

# ---- 2. STFT-heavy fine-tune ---------------------------------------------------------------
log "step 2: $RUN (STFT every 2nd step, 2 epochs) from $INIT"
python scripts/train_dac_adapter.py --device cuda --config config/quick_same_4s_long_w768_stft2.yaml --split "$SPLIT" \
    --run-name "$RUN" --init-from "$INIT" > "logs_run/$RUN.out" 2>&1 || fail "$RUN training"
log "fine-tune done: $(grep 'Best val loss' logs_run/$RUN.out | tail -1)"
sync_all

# ---- 3. scan ---------------------------------------------------------------------------------------
log "step 3: scan"
python scripts/score_checkpoints.py checkpoints/quick_$RUN > logs_run/scan_$RUN.out 2>&1 || fail "scan"
NEW=$(python -c "import json; print(json.load(open('output/eval/scan_quick_$RUN/selection.json'))['selected'])") || fail "selection"
log "selected: $NEW"
sync_all

# ---- 4. eval + listen re-score ---------------------------------------------------------------------------
log "step 4: eval"
python scripts/evaluate_adapter.py --pianos German_Concert_for_salmon --out-dir output/eval/same_exp6_4s \
    --checkpoint "$PREV" "$NEW" --duration 4.0 > logs_run/eval_same_exp6_4s.out 2>&1 || fail "eval"
python scripts/rescore_listen.py output/eval/same_exp6_4s > logs_run/rescore_same_exp6_4s.out 2>&1 || fail "rescore"
log "eval done"
sync_all
log "PIPELINE_DONE"
