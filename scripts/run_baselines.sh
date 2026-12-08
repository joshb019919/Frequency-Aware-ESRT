#!/usr/bin/env bash
# Baselines and data check (minutes, no training):
#   scripts/run_baselines.sh
#   1. bilinear + bicubic on Set5, Set14, BSDS300, Manga109              -> final_results/x2/{bilinear,bicubic}/
#   2. data check: re-test final_results/x2/lowpass on this machine and compare per image with the committed
#      numbers; the test mode that matches is saved in experiment/run_fft/test_mode for the other scripts
#   3. Set14 tests of the 4 committed models (lowpass + 3 DWT)           -> final_results/x2/<config>/set14/
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=1
PY=.venv/bin/python
MODE_FILE=experiment/run_fft/test_mode
export CUDA_VISIBLE_DEVICES=$GPU

have_set() { $PY -c "from data import benchmarks; benchmarks.resolve('$1', 2, '.')" 2>/dev/null; }
test_one() {  # test_one CHECKPOINT MODEL_FLAGS SET OUT_DIR MODE [REF_DIR]
  local ref=()
  if [ -n "${6:-}" ]; then ref=(--ref_test_dir "$6"); fi
  if [ -f "$4/test_x2_summary.json" ]; then return 0; fi
  mkdir -p "$4"
  $PY test.py --test_sets "$3" --bench_root . --checkpoint "$1" --upscale_factor 2 $2 \
    --output_folder "results/run_fft/$(basename "$(dirname "$1")")/$3" --plot_path "$4/test_x2.png" "$5" ${ref[@]+"${ref[@]}"} \
    2>&1 | tee "$4/test.log" | grep "^Mean PSNR" || true
}

echo "== 1. bilinear + bicubic"
$PY scripts/interp_baselines.py --bench_root .

echo "== 2. data check: re-test final_results/x2/lowpass and compare per image"
best=""
for mode in --fast --no-fast; do
  ok=1; tested=0
  for set in set5 bsds300 manga109; do
    sub=$([ $set = set5 ] && echo "" || echo "$set")
    committed=final_results/x2/lowpass/$sub/test_x2_summary.json
    if [ ! -f "$committed" ] || ! have_set $set; then continue; fi
    out=experiment/run_fft/verify_lowpass${mode//-/_}/$set
    test_one final_results/x2/lowpass/epoch_1000.pth "" $set "$out" $mode
    tested=1
    $PY scripts/compare_summaries.py "$committed" "$out/test_x2_summary.json" --label "lowpass $set $mode" || ok=0
  done
  if [ $tested = 1 ] && [ $ok = 1 ]; then best=$mode; break; fi
done
mkdir -p "$(dirname "$MODE_FILE")"
if [ -n "$best" ]; then
  echo "$best" > "$MODE_FILE"
  echo "data check passed with $best: new results are comparable with the committed ones"
else
  echo --fast > "$MODE_FILE"
  echo "WARNING: this machine does not reproduce the committed per-image numbers (see MISMATCH above)."
fi
MODE=$(cat "$MODE_FILE")

echo "== 3. Set14 tests of the committed models ($MODE)"
if have_set set14; then
  test_one final_results/x2/lowpass/epoch_1000.pth "" set14 final_results/x2/lowpass/set14 $MODE
  test_one final_results/x2/dwt_c1_gr1_norm/epoch_1000.pth "--freq dwt --conv 1 --global_res 1 --ll_norm 1" \
    set14 final_results/x2/dwt_c1_gr1_norm/set14 $MODE final_results/x2/lowpass/set14
  test_one final_results/x2/dwt_c3_gr1_skipnorm/epoch_1000.pth "--freq dwt --conv 3 --global_res 1 --dwt_skip 1 --ll_norm 1" \
    set14 final_results/x2/dwt_c3_gr1_skipnorm/set14 $MODE final_results/x2/lowpass/set14
  test_one final_results/x2/dwt_cband_gr1_skipnorm/epoch_1000.pth "--freq dwt --conv band --global_res 1 --dwt_skip 1 --ll_norm 1" \
    set14 final_results/x2/dwt_cband_gr1_skipnorm/set14 $MODE final_results/x2/lowpass/set14
fi

$PY scripts/summarize_results.py
