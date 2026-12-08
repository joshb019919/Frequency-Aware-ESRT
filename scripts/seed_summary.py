"""Per-run and running-average metrics for the multi-seed runs.

Scans <run_dir>/exp_<config>_s<seed>/ (finished runs only: test_x2_summary.json present), adds the seed-1 runs
already in final_results/x2/, and writes
  <run_dir>/seed_metrics.csv   config,seed,set,metric,value        (one row per run/set/metric)
  <run_dir>/seed_summary.csv   config,set,metric,n,mean,std,seeds  (running average over the seeds finished so far)
and prints a PSNR/SSIM digest. Usage: python scripts/seed_summary.py [run_dir]
"""
import csv, glob, json, os, re, statistics as st, sys

RUN = sys.argv[1] if len(sys.argv) > 1 else "experiment/run_seeds_e1000_gpu0"
SETS = ("set5", "set14", "bsds300", "manga109")
SEED1 = {"lowpass": "final_results/x2/lowpass",
         "c3_win": "final_results/x2/dwt_c3_gr1_skipnorm_win_e1000",
         "cband_win": "final_results/x2/dwt_cband_gr1_skipnorm_win_e1000",
         "c3_win_fft1.5": "final_results/x2/dwt_c3_gr1_skipnorm_fl1.5_win_e1000",
         "cband_win_fft1.5": "final_results/x2/dwt_cband_gr1_skipnorm_fl1.5_win_e1000"}


def run_metrics(d):
    j = json.load(open(os.path.join(d, "test_x2_summary.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "test_x2_freq.csv"))))
    out = {}
    for s in SETS:
        r = [x for x in rows if x["set"].lower() == s]
        if not r:
            continue
        m = {k: st.mean(float(x[k]) for x in r) for k in r[0] if k not in ("set", "image")}
        k2 = [k for k in j if k.lower() == s][0]
        m["PSNR"], m["SSIM"] = st.mean(j[k2]["psnr"]), st.mean(j[k2]["ssim"])
        out[s] = m
    return out


runs = {}  # (config, seed) -> {set: {metric: value}}
for cfg, d in SEED1.items():
    if os.path.exists(os.path.join(d, "test_x2_summary.json")):
        runs[(cfg, 1)] = run_metrics(d)
for d in sorted(glob.glob(os.path.join(RUN, "exp_*_s*"))):
    m = re.match(r"exp_(.+)_s(\d+)$", os.path.basename(d))
    if m and os.path.exists(os.path.join(d, "test_x2_summary.json")):
        runs[(m.group(1), int(m.group(2)))] = run_metrics(d)

with open(os.path.join(RUN, "seed_metrics.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["config", "seed", "set", "metric", "value"])
    for (cfg, seed), sets in sorted(runs.items()):
        for s, ms in sets.items():
            for k, v in sorted(ms.items()):
                w.writerow([cfg, seed, s, k, repr(v)])
summ = {}
with open(os.path.join(RUN, "seed_summary.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["config", "set", "metric", "n", "mean", "std", "seeds"])
    for cfg in sorted({c for c, _ in runs}):
        seeds = sorted(sd for c, sd in runs if c == cfg)
        for s in SETS:
            for k in sorted(runs[(cfg, seeds[0])].get(s, {})):
                v = [runs[(cfg, sd)][s][k] for sd in seeds if s in runs[(cfg, sd)]]
                sdv = st.stdev(v) if len(v) > 1 else float("nan")
                w.writerow([cfg, s, k, len(v), repr(st.mean(v)), repr(sdv), "+".join(map(str, seeds))])
                summ[(cfg, s, k)] = (len(v), st.mean(v), sdv)
for cfg in sorted({c for c, _ in runs}):
    seeds = sorted(sd for c, sd in runs if c == cfg)
    print("%s seeds=%s" % (cfg, seeds))
    for s in SETS:
        if (cfg, s, "PSNR") in summ:
            n, mu, sd = summ[(cfg, s, "PSNR")]
            print("  %-8s PSNR %.3f +/- %.3f   SSIM %.4f" % (s, mu, sd, summ[(cfg, s, "SSIM")][1]))
