#!/usr/bin/env bash
# DWT + FFT loss (V3): the 3 DWT variants trained with the FFT loss, lambda 0.1 (best of run_fft.sh), on GPU 0.
#   scripts/run_dwt_fft.sh
# Trains each config (1000 epochs), tests it on Set5/Set14/BSDS300/Manga109 and copies the result to
# final_results/x2/<config>/. Configs already in final_results/x2/ are skipped, so re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=0
RUN=run_dwt_fft_gpu0   # training folder: experiment/$RUN/exp_<config>/
CONFIGS="dwt_c1_gr1_norm_fl0.1 dwt_c3_gr1_skipnorm_fl0.1 dwt_cband_gr1_skipnorm_fl0.1"
TRAIN_ARGS="--freq_lambdas 0.1"   # experiments.py options that create these configs
flags() {                             # model flags of a config, for test.py
  case $1 in
    dwt_c1_gr1_norm_*)        echo "--freq dwt --conv 1 --global_res 1 --ll_norm 1" ;;
    dwt_c3_gr1_skipnorm_*)    echo "--freq dwt --conv 3 --global_res 1 --dwt_skip 1 --ll_norm 1" ;;
    dwt_cband_gr1_skipnorm_*) echo "--freq dwt --conv band --global_res 1 --dwt_skip 1 --ll_norm 1" ;;
  esac
}

PY=.venv/bin/python
MODE=$(cat experiment/run_fft/test_mode 2>/dev/null || echo --fast)   # test mode found by run_baselines.sh
LOG=experiment/$RUN/worker.log
mkdir -p "experiment/$RUN"
# The lowpass baseline, copied in (never retrained) so the training plots show it as a reference.
if [ ! -f "experiment/$RUN/exp_lowpass/epoch_1000.pth" ]; then
  mkdir -p "experiment/$RUN/exp_lowpass"; cp -R final_results/x2/lowpass/. "experiment/$RUN/exp_lowpass/"
fi

for cfg in $CONFIGS; do
  exp=experiment/$RUN/exp_$cfg
  out=final_results/x2/$cfg
  if [ -f "$out/epoch_1000.pth" ]; then echo "[$cfg] already done: $out"; continue; fi
  if [ -n "$(find "$exp/train.log" -mmin -15 2>/dev/null)" ]; then
    echo "[$cfg] is training right now in $exp, not started twice"; continue
  fi

  # 1. train, then test on Set5 (--force restarts an interrupted run; a finished one is not retrained)
  if [ ! -f "$exp/epoch_1000.pth" ]; then
    echo "[$cfg] training on GPU $GPU:  tail -F $LOG"
    printf '\n===== %s  %s  GPU %s  %s  (git %s)\n' "$(date '+%F %T')" "$0" "$GPU" "$cfg" "$(git rev-parse --short HEAD)" >> "$LOG"
    CUDA_VISIBLE_DEVICES=$GPU $PY experiments.py --root div2k --run_id "$RUN" --epochs 1000 --scale 2 \
      $TRAIN_ARGS --only "$cfg" --force >> "$LOG" 2>&1 || true
    if [ ! -f "$exp/epoch_1000.pth" ]; then echo "[$cfg] training failed, see $LOG" >&2; continue; fi
  fi

  # 2. test on Set14, BSDS300, Manga109 (a set that is not on this machine is skipped)
  for set in set14 bsds300 manga109; do
    if [ -f "$exp/$set/test_x2_summary.json" ]; then continue; fi
    if ! $PY -c "from data import benchmarks; benchmarks.resolve('$set', 2, '.')" 2>/dev/null; then
      echo "[$cfg] $set is not on this machine, skipped"; continue
    fi
    mkdir -p "$exp/$set"
    CUDA_VISIBLE_DEVICES=$GPU $PY test.py --test_sets $set --bench_root . --checkpoint "$exp/epoch_1000.pth" \
      --upscale_factor 2 $(flags "$cfg") --output_folder "results/$RUN/exp_$cfg/$set" \
      --plot_path "$exp/$set/test_x2.png" --ref_test_dir "final_results/x2/lowpass/$set" $MODE \
      2>&1 | tee "$exp/$set/test.log" | grep "^Mean PSNR" | sed "s/^/[$cfg] $set /" || true
  done

  # 3. copy to final_results/x2/<config>/ for the report, with run_info.json saying how it was made
  mkdir -p "$out"
  for f in epoch_1000.pth curves.png freq_curves.png history.json train.log test.log \
           test_x2.png test_x2_freq.png test_x2_freq.csv test_x2_summary.json; do
    if [ -f "$exp/$f" ]; then cp "$exp/$f" "$out/"; fi
  done
  for set in set14 bsds300 manga109; do
    if [ -d "$exp/$set" ]; then mkdir -p "$out/$set"; cp "$exp/$set/"* "$out/$set/"; fi
  done
  cat > "$out/run_info.json" <<EOF
{
  "config": "$cfg",
  "script": "$0",
  "train_args": "$TRAIN_ARGS",
  "model_flags": "$(flags "$cfg")",
  "epochs": 1000,
  "gpu": $GPU,
  "run_folder": "$exp",
  "test_mode": "$MODE",
  "git_commit": "$(git rev-parse HEAD)",
  "packaged": "$(date '+%FT%T')"
}
EOF
  echo "[$cfg] saved to $out"
done

$PY scripts/summarize_results.py
