#!/usr/bin/env bash
# same_experiment5.sh - runs ON a fresh vast.ai instance, fully unattended (~12-14 h).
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
# Usage (on the instance): tmux new -d -s exp 'bash /root/same_experiment5.sh'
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



# ---- 1. SAME-L latents + comparison checkpoint ----------------------------------------
log "step 1: encode the training set with SAME-L; pull quick_same_4s_stft"
for part in train val; do
  python scripts/precompute_dac_latents.py --codec same-l --device cuda \
      --data-dir data/vst_piano/$part --output-dir data/same_l_latents/$part \
      > logs_run/encode_$part.out 2>&1 || fail "encode $part"
done
PREV=checkpoints/quick_same_4s_stft/best_model.pt
rclone copyto "b2:$B2_BUCKET/checkpoints/quick_same_4s_stft/best_model.pt" "$PREV" || fail "pull quick_same_4s_stft"
log "latents: $(ls data/same_l_latents/train | wc -l) train / $(ls data/same_l_latents/val | wc -l) val"

# ---- 2. long baselines in parallel ---------------------------------------------------------
log "step 2: same_4s_long (512) and same_4s_long_w768 (768), 70 epochs, in parallel"
train same_4s_long config/quick_same_4s_long.yaml & P1=$!
train same_4s_long_w768 config/quick_same_4s_long_w768.yaml & P2=$!
sleep 900
log "speed after ~15 min: 512 $(speed same_4s_long) | 768 $(speed same_4s_long_w768)"
( while kill -0 $P1 2>/dev/null || kill -0 $P2 2>/dev/null; do sleep 3600
    log "progress: 512 $(grep -c '^Epoch' logs_run/same_4s_long.out) ep, $(grep 'New best' logs_run/same_4s_long.out | tail -1 | tr -d ' ') | 768 $(grep -c '^Epoch' logs_run/same_4s_long_w768.out) ep, $(grep 'New best' logs_run/same_4s_long_w768.out | tail -1 | tr -d ' ')"
  done ) &
wait $P1 || fail "same_4s_long training"
wait $P2 || fail "same_4s_long_w768 training"
log "baselines done: 512 $(grep 'Best val loss' logs_run/same_4s_long.out | tail -1) | 768 $(grep 'Best val loss' logs_run/same_4s_long_w768.out | tail -1)"
sync_all

# ---- 3. STFT fine-tunes in parallel --------------------------------------------------------------
log "step 3: STFT fine-tunes (3 epochs each, one after the other: two SAME-L decoders do not fit in 24 GB)"
train same_4s_long_stft config/quick_same_4s_long_stft.yaml --init-from checkpoints/quick_same_4s_long/best_model.pt \
  || fail "same_4s_long_stft training"
train same_4s_long_w768_stft config/quick_same_4s_long_w768_stft.yaml --init-from checkpoints/quick_same_4s_long_w768/best_model.pt \
  || fail "same_4s_long_w768_stft training"
log "fine-tunes done"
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
