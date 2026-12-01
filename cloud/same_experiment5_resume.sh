#!/usr/bin/env bash
# same_experiment5_resume.sh <pid> - resumes same_experiment5.sh ON a fresh vast.ai instance, fully unattended (~12-14 h).
# Is SAME-L under-trained, and is the adapter too small? Two from-scratch 4 s SAME-L
# baselines, 70 epochs, IN PARALLEL:
#   same_4s_long       inner_dim 512 (config/quick_same_4s_long.yaml)
#   same_4s_long_w768  inner_dim 768 (config/quick_same_4s_long_w768.yaml)
# then a 3-epoch STFT fine-tune of each, scans, and two evals against the current
# best SAME-L model (quick_same_4s_stft, 20+3 epochs):
#   same_exp5_4s_on2  fed 4 s, scored on the first 2 s (comparable with DAC)
#   same_exp5_4s      fed 4 s, scored on 4 s
# Syncs to B2 every 5 min and at the end. Last line of /root/mst/pipeline.out:
# PIPELINE_DONE or PIPELINE_FAILED <step>. No `set -x` (B2 key in env).
# (was) Usage: tmux new -d -s exp 'bash /root/same_experiment5.sh'
set -uo pipefail
source /root/.b2.env
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT="$B2_KEY_ID" RCLONE_CONFIG_B2_KEY="$B2_APP_KEY"
mkdir -p /root/mst && cd /root/mst
LOG=/root/mst/pipeline.out
SPLIT=config/splits/lopo_german_concert.json
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
sync_all() {
  rclone copy /root/mst/checkpoints/ "b2:$B2_BUCKET/checkpoints" --include "quick_same_4s_long*/**" --quiet
  rclone copy /root/mst/output/eval "b2:$B2_BUCKET/eval" --include "{same_exp5_*,scan_quick_same_4s_long*}/**" --quiet
  rclone copy /root/mst/logs_run "b2:$B2_BUCKET/logs/same_experiment5" --quiet
  rclone copy "$LOG" "b2:$B2_BUCKET/logs/same_experiment5" --quiet
}
fail() { log "PIPELINE_FAILED $1"; sync_all; exit 1; }

train() {   # train <name> <config> [extra args...]
  local name=$1 cfg=$2; shift 2
  python scripts/train_dac_adapter.py --device cuda --config "$cfg" --split "$SPLIT" \
      --run-name "$name" "$@" > "logs_run/$name.out" 2>&1
}
speed() { tr '\r' '\n' < "logs_run/$1.out" | grep -o '[0-9.]*it/s' | tail -50 | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1] " it/s"}'; }
selected() { python -c "import json; print(json.load(open('output/eval/scan_$1/selection.json'))['selected'])"; }



. /root/sv/bin/activate
mkdir -p logs_run
( while true; do sleep 300; sync_all 2>/dev/null; done ) &
SYNCER=$!
trap 'kill $SYNCER 2>/dev/null' EXIT
PREV=checkpoints/quick_same_4s_stft/best_model.pt

# ---- 3 (resumed). wait for the 512 fine-tune, then the 768 fine-tune alone -------------------
log "resume: the 768 STFT fine-tune ran out of GPU memory beside the 512 one; waiting for 512 (pid $1)"
while kill -0 "$1" 2>/dev/null; do sleep 60; done
grep -q 'Best val loss' logs_run/same_4s_long_stft.out || fail "same_4s_long_stft training"
log "512 fine-tune done: $(grep 'Best val loss' logs_run/same_4s_long_stft.out | tail -1)"
mv logs_run/same_4s_long_w768_stft.out logs_run/same_4s_long_w768_stft.oom.out
rm -rf checkpoints/quick_same_4s_long_w768_stft
train same_4s_long_w768_stft config/quick_same_4s_long_w768_stft.yaml --init-from checkpoints/quick_same_4s_long_w768/best_model.pt \
  || fail "same_4s_long_w768_stft training"
log "768 fine-tune done: $(grep 'Best val loss' logs_run/same_4s_long_w768_stft.out | tail -1)"
sync_all

# ---- 4. scans -----------------------------------------------------------------------------------------
log "step 4: scans"
for r in same_4s_long same_4s_long_w768 same_4s_long_stft same_4s_long_w768_stft; do
  python scripts/score_checkpoints.py checkpoints/quick_$r > logs_run/scan_$r.out 2>&1 || fail "$r scan"
done
A=$(selected quick_same_4s_long); B=$(selected quick_same_4s_long_w768)
C=$(selected quick_same_4s_long_stft); D=$(selected quick_same_4s_long_w768_stft)
log "selected: $A $B $C $D"
sync_all

# ---- 5. evals ---------------------------------------------------------------------------------------------
ev() {  # ev <out> <args...>
  local out=$1; shift
  python scripts/evaluate_adapter.py --pianos German_Concert_for_salmon --out-dir output/eval/$out "$@" \
      > logs_run/eval_$out.out 2>&1 || fail "eval $out"
  log "eval $out done"; sync_all
}
log "step 5: evals"
ev same_exp5_4s_on2 --checkpoint "$PREV" "$A" "$B" "$C" "$D" --duration 4.0 --score-window 2.0
ev same_exp5_4s     --checkpoint "$PREV" "$A" "$B" "$C" "$D" --duration 4.0
log "PIPELINE_DONE"
