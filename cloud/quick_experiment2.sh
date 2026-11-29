#!/usr/bin/env bash
# quick_experiment2.sh - runs ON the instance (after bootstrap.sh).
# Experiment 2: pitch-stability loss. Unattended:
#   1. pull experiment 1's baseline + stft_ft checkpoints from B2
#   2. from the baseline checkpoint, two 5-epoch fine-tunes IN PARALLEL:
#        stft_pitch1   STFT loss + pitch-stability loss weight 1
#        stft_pitch3   STFT loss + pitch-stability loss weight 3
#      (stft_ft from experiment 1 = the same with pitch weight 0)
#   3. scan both, full eval of baseline, stft_ft and the two selected checkpoints
#      (re-evaluates experiment 1's models so all four have the wobble metric)
# Syncs to B2 every 5 min and at the end. Last line of /root/mst/pipeline.out:
# PIPELINE_DONE or PIPELINE_FAILED <step>.
set -uo pipefail
cd /root/mst
source /root/.b2.env
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT="$B2_KEY_ID" RCLONE_CONFIG_B2_KEY="$B2_APP_KEY"

SPLIT=config/splits/lopo_german_concert.json
LOG=/root/mst/pipeline.out
BASE=checkpoints/quick_baseline/best_model.pt
STFT=checkpoints/quick_stft_ft/best_model.pt
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
sync_all() {
  rclone copy /root/mst/checkpoints/ "b2:$B2_BUCKET/checkpoints" --include "quick_stft_pitch*/**" --quiet
  rclone copy /root/mst/output/eval "b2:$B2_BUCKET/eval" --include "{scan_quick_stft_pitch*,quick_exp2}/**" --quiet
  rclone copy /root/mst/logs_run "b2:$B2_BUCKET/logs/quick_experiment2" --quiet
  rclone copy "$LOG" "b2:$B2_BUCKET/logs/quick_experiment2" --quiet
}
fail() { log "PIPELINE_FAILED $1"; sync_all; exit 1; }
mkdir -p logs_run

( while true; do sleep 300; sync_all 2>/dev/null; done ) &
SYNCER=$!
trap 'kill $SYNCER 2>/dev/null' EXIT

train() {   # train <name> <config> [extra args...] ; output -> logs_run/<name>.out
  local name=$1 cfg=$2; shift 2
  python scripts/train_dac_adapter.py --device cuda --config "$cfg" --split "$SPLIT" \
      --run-name "$name" "$@" > "logs_run/$name.out" 2>&1
}
speed() { grep -o '[0-9.]*it/s' "logs_run/$1.out" | tail -50 | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1] " (median of last 50 readings)"}'; }

log "step 1: pull experiment 1 checkpoints"
for c in "$BASE" "$STFT"; do
  rclone copyto "b2:$B2_BUCKET/$c" "$c" --quiet || fail "pull $c"
done

log "step 2: fine-tunes from $BASE (stft_pitch1 and stft_pitch3 in parallel)"
train stft_pitch1 config/quick_stft_pitch1.yaml --init-from "$BASE" & P1=$!
train stft_pitch3 config/quick_stft_pitch3.yaml --init-from "$BASE" & P2=$!
sleep 300
log "speed after ~5 min (sharing the GPU): pitch1 $(speed stft_pitch1) | pitch3 $(speed stft_pitch3)"
wait $P1 || fail "stft_pitch1 training"
wait $P2 || fail "stft_pitch3 training"
log "fine-tunes done"

log "step 3: scans + full eval"
for r in stft_pitch1 stft_pitch3; do
  python scripts/score_checkpoints.py "checkpoints/quick_$r" > "logs_run/scan_$r.out" 2>&1 || fail "$r scan"
done
SEL=$(python -c "
import json
print(' '.join(json.load(open(f'output/eval/scan_quick_{r}/selection.json'))['selected']
               for r in ('stft_pitch1', 'stft_pitch3')))")
log "selected: $SEL"
python scripts/evaluate_adapter.py --checkpoint $BASE $STFT $SEL --pianos German_Concert_for_salmon \
    --out-dir output/eval/quick_exp2 > logs_run/eval_exp2.out 2>&1 || fail "full eval"
sync_all
log "PIPELINE_DONE"
