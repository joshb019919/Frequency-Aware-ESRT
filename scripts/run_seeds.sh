#!/usr/bin/env bash
# Seed repeats over the full combination grid
#   {lowpass, DWT c3 (skip+norm), DWT cband (skip+norm)} x {no window, window} x {L1, L1 + 1.5 * FFT-L1}
# Five of these 12 are being run for seeds 1-4 on Josh's computer (not babbage):
#   lowpass, dwt_c3_gr1_skipnorm_win, dwt_cband_gr1_skipnorm_win,
#   dwt_c3_gr1_skipnorm_fl1.5_win, dwt_cband_gr1_skipnorm_fl1.5_win
# so by default this script runs the other 7, for the same seeds 1-4:
#   lowpass_win  lowpass_fl1.5  lowpass_fl1.5_win
#   dwt_c3_gr1_skipnorm     dwt_c3_gr1_skipnorm_fl1.5
#   dwt_cband_gr1_skipnorm  dwt_cband_gr1_skipnorm_fl1.5
#
# All 28 runs (7 configs x 4 seeds) go one after another on one GPU: seed 1 (all 7 configs), then seed 2, ...
# Activate the env first; the script uses the `python` it finds on PATH.
#   conda activate <env>    (or: source <venv>/bin/activate)
#   nohup scripts/run_seeds.sh > seeds.out 2>&1 &        # survives logout; follow with: tail -F seeds.out
# Optional overrides:  GPU=1 scripts/run_seeds.sh    SEEDS="3 4" ...    CONFIGS="lowpass_win lowpass_fl1.5" ...
#
# Each config is trained for 1000 epochs in experiment/run_seeds_s<seed>/exp_<config>/, tested on
# Set5/Set14/BSDS300/Manga109 and copied to final_results/x2/seeds/s<seed>/<config>/.
# Configs already there are skipped, so re-running resumes; a config whose train.py is still running
# is left alone, so copies of this script on different GPUs never train the same one.
# Tables: python scripts/summarize_results.py --root final_results/x2/seeds/s<seed>
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
SEEDS=${SEEDS:-"1 2 3 4"}
CONFIGS=${CONFIGS:-"lowpass_win lowpass_fl1.5 lowpass_fl1.5_win dwt_c3_gr1_skipnorm dwt_c3_gr1_skipnorm_fl1.5 dwt_cband_gr1_skipnorm dwt_cband_gr1_skipnorm_fl1.5"}
EPOCHS=1000
LAMBDA=1.5

train_args() {   # experiments.py options that create a config (used with --only <config>)
  local a=""
  case $1 in *_fl$LAMBDA|*_fl${LAMBDA}_win) a="--freq_lambdas $LAMBDA" ;; esac
  case $1 in *_win) a="$a --window" ;; esac
  echo $a
}
flags() {        # model flags of a config, for test.py (the FFT loss is training-only)
  local f=""
  case $1 in
    lowpass*)                 f="" ;;
    dwt_c3_gr1_skipnorm*)     f="--freq dwt --conv 3 --global_res 1 --dwt_skip 1 --ll_norm 1" ;;
    dwt_cband_gr1_skipnorm*)  f="--freq dwt --conv band --global_res 1 --dwt_skip 1 --ll_norm 1" ;;
    *) echo "unknown config $1" >&2; exit 1 ;;
  esac
  case $1 in *_win) f="$f --attn window" ;; esac
  echo $f
}
for cfg in $CONFIGS; do flags "$cfg" > /dev/null; done   # fail now on a typo, not after days of training

PY=${PY:-python}   # the activated env's python
# Every package train.py/test.py import, checked before any training (pip name in brackets when it differs).
missing=$($PY - <<'PYEOF'
import importlib
mods = {"torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "scipy": "scipy", "skimage": "scikit-image",
        "cv2": "opencv-python-headless", "PIL": "Pillow", "matplotlib": "matplotlib", "pywt": "PyWavelets",
        "thop": "thop", "lpips": "lpips", "DISTS_pytorch": "DISTS_pytorch"}
bad = []
for m, pip in mods.items():
    try:
        importlib.import_module(m)
    except Exception:
        bad.append(pip)
print(" ".join(bad))
PYEOF
) || missing="python failed to start"
if [ -n "$missing" ]; then
  echo "'$PY' is missing: $missing" >&2
  echo "activate the env, then:  pip install -r requirements.txt   (torch itself: see the top of requirements.txt)" >&2; exit 1
fi
echo "python: $(command -v $PY)   GPU: $GPU   seeds: $SEEDS"
echo "configs: $CONFIGS"
MODE=$(cat experiment/run_fft/test_mode 2>/dev/null || echo --fast)   # test mode found by run_baselines.sh
want_lowpass=0; for cfg in $CONFIGS; do [ "$cfg" = lowpass ] && want_lowpass=1; done

for seed in $SEEDS; do
  RUN=run_seeds_s$seed                 # training folder: experiment/$RUN/exp_<config>/
  LOG=experiment/$RUN/worker.log
  ref=experiment/$RUN/exp_lowpass      # lowpass reference for the training and test plots
  mkdir -p "experiment/$RUN"
  # Lowpass reference: trained here when it is in CONFIGS, otherwise the committed (seed 1) lowpass is copied in
  # and marked, so it is never packaged as a result of this seed.
  if [ $want_lowpass = 1 ]; then
    if [ -f "$ref/REFERENCE_COPY" ]; then rm -rf "$ref"; fi
  elif [ ! -f "$ref/epoch_$EPOCHS.pth" ]; then
    mkdir -p "$ref"; cp -R final_results/x2/lowpass/. "$ref/"; echo "copy of final_results/x2/lowpass (seed 1)" > "$ref/REFERENCE_COPY"
  fi

  for cfg in $CONFIGS; do
    tag="s$seed $cfg"
    exp=experiment/$RUN/exp_$cfg
    out=final_results/x2/seeds/s$seed/$cfg
    if [ -f "$out/epoch_$EPOCHS.pth" ]; then echo "[$tag] already done: $out"; continue; fi
    if pgrep -f -- "--save_dir $exp " > /dev/null; then   # a train.py of this config is alive (another copy of this script)
      echo "[$tag] is training right now in $exp, not started twice"; continue
    fi

    # 1. train, then test on Set5 (--force restarts an interrupted run; a finished one is not retrained)
    if [ ! -f "$exp/epoch_$EPOCHS.pth" ]; then
      echo "[$tag] training on GPU $GPU:  tail -F $LOG"
      printf '\n===== %s  %s  GPU %s  seed %s  %s  (git %s)\n' "$(date '+%F %T')" "$0" "$GPU" "$seed" "$cfg" \
        "$(git rev-parse --short HEAD)" >> "$LOG"
      start=$(date +%s)
      CUDA_VISIBLE_DEVICES=$GPU $PY experiments.py --root div2k --run_id "$RUN" --epochs $EPOCHS --scale 2 \
        --seed "$seed" $(train_args "$cfg") --only "$cfg" --force >> "$LOG" 2>&1 || true
      if [ ! -f "$exp/epoch_$EPOCHS.pth" ]; then
        echo "[$tag] training failed, see $LOG" >&2
        if [ $(( $(date +%s) - start )) -lt 600 ]; then   # failed within 10 min: a setup problem, every run would hit it
          echo "--- last lines of $exp/train.log (train.py's own output):" >&2; tail -n 40 "$exp/train.log" >&2
          echo "Stopped: fix the error above and re-run (finished configs are skipped)." >&2; exit 1
        fi
        continue
      fi
    fi

    # 2. test on Set14, BSDS300, Manga109 (a set that is not on this machine is skipped)
    for set in set14 bsds300 manga109; do
      if [ -f "$exp/$set/test_x2_summary.json" ]; then continue; fi
      if ! $PY -c "from data import benchmarks; benchmarks.resolve('$set', 2, '.')" 2>/dev/null; then
        echo "[$tag] $set is not on this machine, skipped"; continue
      fi
      refarg=()
      if [ "$cfg" != lowpass ] && [ -f "$ref/$set/test_x2_summary.json" ]; then refarg=(--ref_test_dir "$ref/$set"); fi
      mkdir -p "$exp/$set"
      CUDA_VISIBLE_DEVICES=$GPU $PY test.py --test_sets $set --bench_root . --checkpoint "$exp/epoch_$EPOCHS.pth" \
        --upscale_factor 2 $(flags "$cfg") --output_folder "results/$RUN/exp_$cfg/$set" \
        --plot_path "$exp/$set/test_x2.png" ${refarg[@]+"${refarg[@]}"} $MODE \
        2>&1 | tee "$exp/$set/test.log" | grep "^Mean PSNR" | sed "s/^/[$tag] $set /" || true
    done

    # 3. copy to final_results/x2/seeds/s<seed>/<config>/, with run_info.json saying how it was made
    mkdir -p "$out"
    for f in epoch_$EPOCHS.pth curves.png freq_curves.png history.json train.log test.log \
             test_x2.png test_x2_freq.png test_x2_freq.csv test_x2_summary.json; do
      if [ -f "$exp/$f" ]; then cp "$exp/$f" "$out/"; fi
    done
    for set in set14 bsds300 manga109; do
      if [ -d "$exp/$set" ]; then mkdir -p "$out/$set"; cp "$exp/$set/"* "$out/$set/"; fi
    done
    cat > "$out/run_info.json" <<EOF
{
  "config": "$cfg",
  "seed": $seed,
  "script": "$0",
  "train_args": "$(train_args "$cfg")",
  "model_flags": "$(flags "$cfg")",
  "epochs": $EPOCHS,
  "gpu": "$GPU",
  "host": "$(hostname)",
  "run_folder": "$exp",
  "test_mode": "$MODE",
  "git_commit": "$(git rev-parse HEAD)",
  "packaged": "$(date '+%FT%T')"
}
EOF
    echo "[$tag] saved to $out"
  done

  if [ -d "final_results/x2/seeds/s$seed" ]; then $PY scripts/summarize_results.py --root "final_results/x2/seeds/s$seed" || true; fi
done
