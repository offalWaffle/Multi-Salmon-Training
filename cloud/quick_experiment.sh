#!/usr/bin/env bash
# quick_experiment.sh - runs ON the instance (after bootstrap.sh).
# Experiment 1 of the quick-iteration loop, fully unattended:
#   1. quick baseline: 20 epochs, latent loss only, German Concert held out
#   2. audio-domain checkpoint scan -> pick the baseline checkpoint
#   3. from that checkpoint, two 5-epoch fine-tunes IN PARALLEL on the one GPU:
#        stft_ft     STFT loss on (windowed decode + cached target)
#        ft_control  identical, STFT loss off
#   4. scan each fine-tune, then a full eval of the three selected checkpoints
# Everything (checkpoints, scans, eval, logs) syncs to B2 every 5 min and at the
# end. Progress: tail -f /root/mst/pipeline.out. Last line PIPELINE_DONE or
# PIPELINE_FAILED <step>.
#
# Usage (from the instance): bash cloud/quick_experiment.sh   (inside tmux)
set -uo pipefail
cd /root/mst
source /root/.b2.env
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT="$B2_KEY_ID" RCLONE_CONFIG_B2_KEY="$B2_APP_KEY"

SPLIT=config/splits/lopo_german_concert.json
LOG=/root/mst/pipeline.out
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
sync_all() {
  rclone copy /root/mst/checkpoints/ "b2:$B2_BUCKET/checkpoints" --include "quick_*/**" --quiet
  rclone copy /root/mst/output/eval "b2:$B2_BUCKET/eval" --quiet
  rclone copy /root/mst/logs_run "b2:$B2_BUCKET/logs/quick_experiment" --quiet
  rclone copy "$LOG" "b2:$B2_BUCKET/logs/quick_experiment" --quiet
}
fail() { log "PIPELINE_FAILED $1"; sync_all; exit 1; }
mkdir -p logs_run

# background syncer
( while true; do sleep 300; sync_all 2>/dev/null; done ) &
SYNCER=$!
trap 'kill $SYNCER 2>/dev/null' EXIT

train() {   # train <name> <config> [extra args...] ; output -> logs_run/<name>.out
  local name=$1 cfg=$2; shift 2
  python scripts/train_dac_adapter.py --device cuda --config "$cfg" --split "$SPLIT" \
      --run-name "$name" "$@" > "logs_run/$name.out" 2>&1
}
speed() { grep -o '[0-9.]*it/s' "logs_run/$1.out" | tail -50 | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1] " it/s (median of last 50 readings)"}'; }

log "step 1: quick baseline (20 epochs)"
train baseline config/quick_baseline.yaml || fail "baseline training"
log "baseline done: $(speed baseline); $(grep 'Best val loss' logs_run/baseline.out | tail -1)"

log "step 2: scan baseline checkpoints"
python scripts/score_checkpoints.py checkpoints/quick_baseline > logs_run/scan_baseline.out 2>&1 \
  || fail "baseline scan"
BASE=$(python -c "import json; print(json.load(open('output/eval/scan_quick_baseline/selection.json'))['selected'])")
log "selected baseline checkpoint: $BASE"
sync_all

log "step 3: fine-tunes from $BASE (stft_ft and ft_control in parallel)"
train stft_ft config/quick_stft_ft.yaml --init-from "$BASE" & P1=$!
train ft_control config/quick_ft_control.yaml --init-from "$BASE" & P2=$!
sleep 240
log "speed after ~4 min (both sharing the GPU): stft_ft $(speed stft_ft) | ft_control $(speed ft_control)"
wait $P1 || fail "stft_ft training"
wait $P2 || fail "ft_control training"
log "fine-tunes done: stft_ft $(speed stft_ft) | ft_control $(speed ft_control)"

log "step 4: scans + full eval"
for r in stft_ft ft_control; do
  python scripts/score_checkpoints.py "checkpoints/quick_$r" > "logs_run/scan_$r.out" 2>&1 || fail "$r scan"
done
SEL=$(python -c "
import json
print(' '.join(json.load(open(f'output/eval/scan_quick_{r}/selection.json'))['selected']
               for r in ('baseline', 'stft_ft', 'ft_control')))")
log "selected: $SEL"
python scripts/evaluate_adapter.py --checkpoint $SEL --pianos German_Concert_for_salmon \
    --out-dir output/eval/quick_exp1 > logs_run/eval_exp1.out 2>&1 || fail "full eval"
sync_all
log "PIPELINE_DONE"
