"""Compare two runs of the same configuration for replication noise (per set and per image).

Reads <run>/<set>/test_x<scale>_summary.json for set5, set14, bsds300 and manga109 and prints, per set:
the mean PSNR/SSIM of each run, their difference, and the per-image PSNR differences (mean |d|, std of d,
max |d|). With --baseline <run> it also puts the gap (mean of the two runs - baseline) next to the noise.

  python scripts/replication_compare.py final_results/x4/lowpass_fl1.5_win_e1000 \
      experiment/run_x4_lowpass_fl1.5_win_rerun --baseline final_results/x4/lowpass_e1000 --scale 4
"""
import argparse
import json
import math
import os

SETS = ("set5", "set14", "bsds300", "manga109")


def load(run, name, scale):
    path = os.path.join(run, name, "test_x{}_summary.json".format(scale))
    if not os.path.exists(path):
        return None
    (_, v), = json.load(open(path)).items()
    return v["psnr"], v["ssim"]


def mean(xs):
    return sum(xs) / len(xs)


def compare(run_a, run_b, scale, baseline=None):
    """Rows of dicts, one per set both runs have; per-image stats need the same image count."""
    rows = []
    for name in SETS:
        a, b = load(run_a, name, scale), load(run_b, name, scale)
        if not a or not b or len(a[0]) != len(b[0]):
            continue
        d = [x - y for x, y in zip(a[0], b[0])]
        md = mean(d)
        row = dict(set=name, n=len(d), psnr_a=mean(a[0]), psnr_b=mean(b[0]), ssim_a=mean(a[1]), ssim_b=mean(b[1]),
                   d_psnr=mean(a[0]) - mean(b[0]), d_ssim=mean(a[1]) - mean(b[1]),
                   mean_abs=mean([abs(x) for x in d]), max_abs=max(abs(x) for x in d),
                   std=math.sqrt(sum((x - md) ** 2 for x in d) / (len(d) - 1)) if len(d) > 1 else 0.0)
        base = load(baseline, name, scale) if baseline else None
        if base and len(base[0]) == len(d):
            row["gap"] = (row["psnr_a"] + row["psnr_b"]) / 2 - mean(base[0])
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--baseline", default=None, help="a different configuration, for the gap-vs-noise column")
    p.add_argument("--scale", type=int, default=2)
    a = p.parse_args()
    rows = compare(a.run_a, a.run_b, a.scale, a.baseline)
    print("| Set | N | A PSNR / SSIM | B PSNR / SSIM | dPSNR | dSSIM | mean abs per-image dPSNR | sd | max abs |"
          + (" gap vs baseline |" if a.baseline else ""))
    print("|---|---:|---|---|---:|---:|---:|---:|---:|" + ("---:|" if a.baseline else ""))
    for r in rows:
        print("| {set} | {n} | {psnr_a:.3f} / {ssim_a:.4f} | {psnr_b:.3f} / {ssim_b:.4f} | {d_psnr:+.3f} | {d_ssim:+.4f} | "
              "{mean_abs:.3f} | {std:.3f} | {max_abs:.3f} |".format(**r)
              + (" {:+.3f} |".format(r["gap"]) if "gap" in r else (" - |" if a.baseline else "")))


if __name__ == "__main__":
    main()
