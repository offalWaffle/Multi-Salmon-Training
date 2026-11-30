#!/usr/bin/env bash
# same_experiment.sh - runs ON a fresh vast.ai instance, fully unattended.
# Moves the quick-iteration loop to SAME-L latents and compares with DAC:
#   0. setup: venv with stable-audio-3 (pins torch 2.7.1) + project deps; pull
#      code, prepared audio (data/vst_piano) and the held-out WAVs from B2
#   1. decay-compander codec test (scripts/test_compander.py), caps 40 and 60 dB
#   2. encode the training set with SAME-L -> data/same_l_latents
#   3. SAME-L quick baseline, 20 epochs (config/quick_same_baseline.yaml)
#   4. audio-domain scan -> pick the baseline checkpoint
#   5. STFT fine-tune through the SAME-L decoder, 3 epochs, audio loss every 4th step
#   6. scan it, full eval of both (v80, as in experiment 1)
#   7. re-score the experiment-1 DAC models with the same eval (new mrstft_audible
#      column), so DAC and SAME-L are compared on identical metrics
# Syncs to B2 every 5 min and at the end. Progress: /root/mst/pipeline.out, last
# line PIPELINE_DONE or PIPELINE_FAILED <step>.
#
# Needs /root/.b2.env (B2_KEY_ID, B2_APP_KEY, B2_BUCKET; mode 600) and b2:$B2_BUCKET/
# code.tar.gz + vst_piano/ (cloud/upload.sh; VST_PIANO=1 to include the audio).
# No `set -x`: the B2 key is in the environment.
# Usage (on the instance): tmux new -d -s exp 'bash /root/same_experiment.sh'
set -uo pipefail
source /root/.b2.env
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT="$B2_KEY_ID" RCLONE_CONFIG_B2_KEY="$B2_APP_KEY"
mkdir -p /root/mst && cd /root/mst
LOG=/root/mst/pipeline.out
SPLIT=config/splits/lopo_german_concert.json
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
sync_all() {
  rclone copy /root/mst/checkpoints/ "b2:$B2_BUCKET/checkpoints" --include "quick_same_*/**" --quiet
  rclone copy /root/mst/output/eval "b2:$B2_BUCKET/eval" --include "{same_*,compander_*,scan_quick_same_*,quick_exp1_rescored}/**" --quiet
  rclone copy /root/mst/logs_run "b2:$B2_BUCKET/logs/same_experiment" --quiet
  rclone copy "$LOG" "b2:$B2_BUCKET/logs/same_experiment" --quiet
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

train() {   # train <name> <config> [extra args...]
  local name=$1 cfg=$2; shift 2
  python scripts/train_dac_adapter.py --device cuda --config "$cfg" --split "$SPLIT" \
      --run-name "$name" "$@" > "logs_run/$name.out" 2>&1
}
speed() { tr '\r' '\n' < "logs_run/$1.out" | grep -o '[0-9.]*it/s' | tail -50 | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1] " it/s"}'; }
selected() { python -c "import json; print(json.load(open('output/eval/scan_$1/selection.json'))['selected'])"; }

# ---- 1. compander test ----------------------------------------------------------
log "step 1: decay-compander codec test"
for cap in 40 60; do
  python scripts/test_compander.py --cap-db $cap --out-dir output/eval/compander_cap$cap \
      > logs_run/compander_cap$cap.out 2>&1 || fail "compander test cap $cap"
done
log "compander done"
sync_all

# ---- 2. SAME-L latents --------------------------------------------------------------
log "step 2: encode the training set with SAME-L"
for part in train val; do
  python scripts/precompute_dac_latents.py --codec same-l --device cuda \
      --data-dir data/vst_piano/$part --output-dir data/same_l_latents/$part \
      > logs_run/encode_$part.out 2>&1 || fail "encode $part"
done
log "latents: $(ls data/same_l_latents/train | wc -l) train / $(ls data/same_l_latents/val | wc -l) val; $(python -c "import torch; print(tuple(torch.load('data/same_l_latents/train/sample_000000.pt', weights_only=False)['latent'].shape))")"

# ---- 3-4. baseline + scan -------------------------------------------------------------
log "step 3: SAME-L quick baseline (20 epochs)"
train same_baseline config/quick_same_baseline.yaml || fail "same_baseline training"
log "baseline done: $(speed same_baseline); $(grep 'Best val loss' logs_run/same_baseline.out | tail -1)"
log "step 4: scan baseline checkpoints"
python scripts/score_checkpoints.py checkpoints/quick_same_baseline > logs_run/scan_same_baseline.out 2>&1 \
  || fail "baseline scan"
BASE=$(selected quick_same_baseline)
log "selected baseline checkpoint: $BASE"
sync_all

# ---- 5. STFT fine-tune ------------------------------------------------------------------
log "step 5: STFT fine-tune from $BASE"
train same_stft_ft config/quick_same_stft_ft.yaml --init-from "$BASE" & P=$!
sleep 600
log "fine-tune speed after ~10 min: $(speed same_stft_ft)"
wait $P || fail "same_stft_ft training"
log "fine-tune done: $(speed same_stft_ft)"

# ---- 6. scan + full eval ------------------------------------------------------------------
log "step 6: scan + full eval"
python scripts/score_checkpoints.py checkpoints/quick_same_stft_ft > logs_run/scan_same_stft_ft.out 2>&1 \
  || fail "fine-tune scan"
FT=$(selected quick_same_stft_ft)
log "selected: $BASE $FT"
python scripts/evaluate_adapter.py --checkpoint "$BASE" "$FT" --pianos German_Concert_for_salmon \
    --out-dir output/eval/same_exp > logs_run/eval_same.out 2>&1 || fail "full eval"
sync_all

# ---- 7. DAC experiment-1 models, same eval ----------------------------------------------
log "step 7: re-score experiment-1 DAC models"
for r in quick_baseline quick_stft_ft; do
  rclone copyto "b2:$B2_BUCKET/checkpoints/$r/best_model.pt" "checkpoints/$r/best_model.pt" || fail "pull $r"
done
python scripts/evaluate_adapter.py --checkpoint checkpoints/quick_baseline/best_model.pt \
    checkpoints/quick_stft_ft/best_model.pt --pianos German_Concert_for_salmon \
    --out-dir output/eval/quick_exp1_rescored > logs_run/eval_dac_rescored.out 2>&1 || fail "DAC re-score"
sync_all
log "PIPELINE_DONE"
