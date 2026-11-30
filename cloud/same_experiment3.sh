#!/usr/bin/env bash
# same_experiment3.sh - runs ON a fresh vast.ai instance, fully unattended.
# Fine-tunes the 4 s SAME-L baseline (quick_same_4s, from B2) for 3 epochs, two
# runs IN PARALLEL from the same checkpoint:
#   same_4s_rc       random crop lengths 1.5-4 s only (control)
#   same_4s_rc_stft  random crop lengths + STFT loss through the SAME-L decoder
# then scans both and runs three evals:
#   same_exp3_4s      fed 4 s, scored on 4 s: quick_same_4s, rc, rc_stft
#   same_exp3_4s_on2  fed 4 s, scored on the first 2 s: comparable with the DAC
#                     models in output/eval/quick_exp1_rescored
#   same_exp3_2s      fed 2 s: does random-crop training fix the collapse on
#                     short input (quick_same_4s had 78% octave errors there)?
# Syncs to B2 every 5 min and at the end. Last line of /root/mst/pipeline.out:
# PIPELINE_DONE or PIPELINE_FAILED <step>. No `set -x` (B2 key in env).
# Usage (on the instance): tmux new -d -s exp 'bash /root/same_experiment3.sh'
set -uo pipefail
source /root/.b2.env
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT="$B2_KEY_ID" RCLONE_CONFIG_B2_KEY="$B2_APP_KEY"
mkdir -p /root/mst && cd /root/mst
LOG=/root/mst/pipeline.out
SPLIT=config/splits/lopo_german_concert.json
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
sync_all() {
  rclone copy /root/mst/checkpoints/ "b2:$B2_BUCKET/checkpoints" --include "quick_same_4s_rc*/**" --quiet
  rclone copy /root/mst/output/eval "b2:$B2_BUCKET/eval" --include "{same_exp3_*,scan_quick_same_4s_rc*}/**" --quiet
  rclone copy /root/mst/logs_run "b2:$B2_BUCKET/logs/same_experiment3" --quiet
  rclone copy "$LOG" "b2:$B2_BUCKET/logs/same_experiment3" --quiet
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



# ---- 1. SAME-L latents + start checkpoint ----------------------------------------------
log "step 1: encode the training set with SAME-L; pull quick_same_4s"
for part in train val; do
  python scripts/precompute_dac_latents.py --codec same-l --device cuda \
      --data-dir data/vst_piano/$part --output-dir data/same_l_latents/$part \
      > logs_run/encode_$part.out 2>&1 || fail "encode $part"
done
BASE=checkpoints/quick_same_4s/best_model.pt
rclone copyto "b2:$B2_BUCKET/checkpoints/quick_same_4s/best_model.pt" "$BASE" || fail "pull quick_same_4s"
log "latents: $(ls data/same_l_latents/train | wc -l) train / $(ls data/same_l_latents/val | wc -l) val; start $BASE"

# ---- 2. fine-tunes in parallel --------------------------------------------------------------
log "step 2: fine-tunes same_4s_rc and same_4s_rc_stft (3 epochs, in parallel)"
train same_4s_rc config/quick_same_4s_rc.yaml --init-from "$BASE" & P1=$!
train same_4s_rc_stft config/quick_same_4s_rc_stft.yaml --init-from "$BASE" & P2=$!
sleep 600
log "speed after ~10 min: rc $(speed same_4s_rc) | rc_stft $(speed same_4s_rc_stft)"
wait $P1 || fail "same_4s_rc training"
wait $P2 || fail "same_4s_rc_stft training"
log "fine-tunes done: rc $(grep 'Best val loss' logs_run/same_4s_rc.out | tail -1) | rc_stft $(grep 'Best val loss' logs_run/same_4s_rc_stft.out | tail -1)"
sync_all

# ---- 3. scans -----------------------------------------------------------------------------------
log "step 3: scans"
for r in same_4s_rc same_4s_rc_stft; do
  python scripts/score_checkpoints.py checkpoints/quick_$r > logs_run/scan_$r.out 2>&1 || fail "$r scan"
done
A=$(selected quick_same_4s_rc); B=$(selected quick_same_4s_rc_stft)
log "selected: $A $B"
sync_all

# ---- 4. evals ---------------------------------------------------------------------------------------
ev() {  # ev <out> <args...>
  local out=$1; shift
  python scripts/evaluate_adapter.py --pianos German_Concert_for_salmon --out-dir output/eval/$out "$@" \
      > logs_run/eval_$out.out 2>&1 || fail "eval $out"
  log "eval $out done"; sync_all
}
log "step 4: evals"
ev same_exp3_4s_on2 --checkpoint "$BASE" "$A" "$B" --duration 4.0 --score-window 2.0
ev same_exp3_4s     --checkpoint "$BASE" "$A" "$B" --duration 4.0
ev same_exp3_2s     --checkpoint "$A" "$B" --duration 2.0
log "PIPELINE_DONE"
