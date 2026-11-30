#!/usr/bin/env bash
# same_experiment2.sh - runs ON a fresh vast.ai instance, fully unattended.
# SAME-L adapter sizing, on the whole 4 s note (43 frames) instead of 2 s:
#   0. setup (as cloud/same_experiment.sh)
#   1. encode the training set with SAME-L -> data/same_l_latents
#   2. two 20-epoch baselines IN PARALLEL, identical except model.dilations:
#        same_4s     DAC-era schedule 1,2,4,8,16,32 (receptive field 253 frames)
#        same_4s_d8  1,2,4,8,1,2 (73 frames, sized for 43-frame crops)
#   3. audio-domain scan of each (4 s window)
#   4. full eval of both at 4 s, and at 2 s next to the first SAME-L baseline
#      (quick_same_baseline, from B2) so they line up with the DAC re-score
#      in output/eval/quick_exp1_rescored
# Syncs to B2 every 5 min and at the end. Last line of /root/mst/pipeline.out:
# PIPELINE_DONE or PIPELINE_FAILED <step>. No `set -x` (B2 key in env).
# Usage (on the instance): tmux new -d -s exp 'bash /root/same_experiment2.sh'
set -uo pipefail
source /root/.b2.env
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT="$B2_KEY_ID" RCLONE_CONFIG_B2_KEY="$B2_APP_KEY"
mkdir -p /root/mst && cd /root/mst
LOG=/root/mst/pipeline.out
SPLIT=config/splits/lopo_german_concert.json
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
sync_all() {
  rclone copy /root/mst/checkpoints/ "b2:$B2_BUCKET/checkpoints" --include "quick_same_4s*/**" --quiet
  rclone copy /root/mst/output/eval "b2:$B2_BUCKET/eval" --include "{same_exp2_*,scan_quick_same_4s*}/**" --quiet
  rclone copy /root/mst/logs_run "b2:$B2_BUCKET/logs/same_experiment2" --quiet
  rclone copy "$LOG" "b2:$B2_BUCKET/logs/same_experiment2" --quiet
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


# ---- 1. SAME-L latents ------------------------------------------------------------
log "step 1: encode the training set with SAME-L"
for part in train val; do
  python scripts/precompute_dac_latents.py --codec same-l --device cuda \
      --data-dir data/vst_piano/$part --output-dir data/same_l_latents/$part \
      > logs_run/encode_$part.out 2>&1 || fail "encode $part"
done
log "latents: $(ls data/same_l_latents/train | wc -l) train / $(ls data/same_l_latents/val | wc -l) val"

# ---- 2. two baselines in parallel -----------------------------------------------------
log "step 2: baselines same_4s and same_4s_d8 (20 epochs, in parallel)"
train same_4s config/quick_same_4s.yaml & P1=$!
train same_4s_d8 config/quick_same_4s_d8.yaml & P2=$!
sleep 600
log "speed after ~10 min: same_4s $(speed same_4s) | same_4s_d8 $(speed same_4s_d8)"
wait $P1 || fail "same_4s training"
wait $P2 || fail "same_4s_d8 training"
log "baselines done: same_4s $(grep 'Best val loss' logs_run/same_4s.out | tail -1) | same_4s_d8 $(grep 'Best val loss' logs_run/same_4s_d8.out | tail -1)"
sync_all

# ---- 3. scans ---------------------------------------------------------------------------
log "step 3: scans"
for r in same_4s same_4s_d8; do
  python scripts/score_checkpoints.py checkpoints/quick_$r > logs_run/scan_$r.out 2>&1 || fail "$r scan"
done
A=$(selected quick_same_4s); B=$(selected quick_same_4s_d8)
log "selected: $A $B"
sync_all

# ---- 4. full evals ------------------------------------------------------------------------
log "step 4: full eval at 4 s, then at 2 s with the first SAME-L baseline"
python scripts/evaluate_adapter.py --checkpoint "$A" "$B" --pianos German_Concert_for_salmon \
    --duration 4.0 --out-dir output/eval/same_exp2_4s > logs_run/eval_4s.out 2>&1 || fail "eval 4s"
rclone copyto "b2:$B2_BUCKET/checkpoints/quick_same_baseline/best_model.pt" \
    checkpoints/quick_same_baseline/best_model.pt || fail "pull quick_same_baseline"
python scripts/evaluate_adapter.py --checkpoint checkpoints/quick_same_baseline/best_model.pt "$A" "$B" \
    --pianos German_Concert_for_salmon --duration 2.0 --out-dir output/eval/same_exp2_2s \
    > logs_run/eval_2s.out 2>&1 || fail "eval 2s"
sync_all
log "PIPELINE_DONE"
