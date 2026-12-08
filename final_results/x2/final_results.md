# Final results: all 1000-epoch runs

All runs are x2 super-resolution on DIV2K (patch 96, batch 16, Adam 2e-4, LR halved every 200 epochs), Y channel, tested with `test.py`. **Bold** = best value in the column over *all* rows (higher is better for PSNR / SSIM / `hf_ratio`; lower for LPIPS and DISTS). Run-to-run replicate noise on Set5 PSNR is about 0.05 dB (see `noise.md`), so most gaps below are not separable from noise.

Manga109 was tested separately for runs that lacked it, with `test.py --bench_root /data/data --fast` plus each run's model flags; the files are in `<run>/manga109/`. The `_e200` and 500-epoch runs and the `*_e1000` rows without a Set5 score are not in the table.

Sources: `final_results/x2/<run>/` (first-machine and second-machine seed-1 runs), `final_results/x2/seeds/s1/` (seed-1 reruns by `scripts/run_seeds.sh`) and `final_results/x2/seeds/s2/` (seed 2). Dashes mean the set was not tested for that run. Set14 is left out: the second machine's Set14 is a different image set (about 33.4 dB) and is not comparable with this machine's (about 32.1 dB). The 500+500 "Adam reset" run was trained 500 epochs, then 500 more with the optimiser state reset. `finals.md` predates the three runs `low-pass +FFT1.5`, `low-pass win +FFT1.5` and `DWT c3 sn +FFT1.5 (full 1000)`, which are included here.

## All runs

| Run | Seed | Set5 PSNR | Set5 SSIM | Set5 LPIPS ↓ | Set5 DISTS ↓ | Set5 hf_ratio | bsds300 PSNR | bsds300 SSIM | manga109 PSNR | manga109 SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low-pass (ESRT) | 1 | 37.763 | 0.9588 | 0.0565 | 0.0821 | 0.5921 | 32.078 | 0.8977 | 37.292 | 0.9714 |
| DWT c1 norm | 1 | 37.773 | 0.9590 | 0.0564 | 0.0817 | 0.6017 | 32.082 | 0.8979 | 37.299 | 0.9715 |
| DWT c3 sn | 1 | 37.802 | 0.9590 | 0.0570 | 0.0816 | 0.5850 | 32.074 | 0.8977 | 37.279 | 0.9714 |
| DWT cband sn | 1 | 37.765 | 0.9590 | 0.0561 | 0.0817 | 0.6085 | 32.083 | 0.8978 | 37.304 | 0.9715 |
| DWT c3 sn +FFT1.5 (500+500, **Adam reset**) | 1 | 37.840 | **0.9592** | 0.0563 | 0.0805 | 0.5987 | 32.099 | 0.8981 | 37.352 | 0.9716 |
| DWT c3 sn win | 1 | 37.787 | 0.9589 | 0.0555 | 0.0815 | 0.6040 | 32.093 | 0.8980 | 37.171 | 0.9710 |
| DWT cband sn win | 1 | 37.792 | 0.9590 | 0.0544 | 0.0819 | **0.6355** | 32.105 | 0.8984 | 37.192 | 0.9712 |
| DWT c3 sn win +FFT1.5 | 1 | 37.830 | **0.9592** | 0.0551 | 0.0807 | 0.6175 | 32.111 | 0.8984 | 37.263 | 0.9714 |
| DWT cband sn win +FFT1.5 | 1 | 37.828 | 0.9591 | 0.0551 | 0.0803 | 0.6176 | 32.120 | 0.8984 | 37.283 | 0.9714 |
| DWT cband sn win (2nd machine) | 1 | 37.820 | 0.9591 | 0.0546 | 0.0814 | 0.6229 | 32.100 | 0.8983 | 37.158 | 0.9711 |
| low-pass win | 1 | 37.810 | 0.9591 | 0.0547 | 0.0808 | 0.6087 | 32.096 | 0.8982 | 37.214 | 0.9712 |
| low-pass +FFT0.01 | 1 | 37.763 | 0.9588 | 0.0563 | 0.0821 | 0.5913 | 32.077 | 0.8977 | 37.258 | 0.9713 |
| low-pass +FFT0.05 | 1 | 37.776 | 0.9588 | 0.0565 | 0.0813 | 0.5947 | 32.075 | 0.8977 | 37.291 | 0.9713 |
| low-pass +FFT0.1 | 1 | 37.792 | 0.9589 | 0.0565 | 0.0813 | 0.5930 | 32.081 | 0.8978 | 37.366 | 0.9715 |
| low-pass win +FFT0.1 | 1 | 37.814 | 0.9590 | 0.0555 | 0.0804 | 0.6052 | 32.099 | 0.8982 | 37.256 | 0.9713 |
| DWT c1 norm +FFT0.1 | 1 | 37.747 | 0.9588 | 0.0562 | 0.0811 | 0.6018 | 32.083 | 0.8979 | 37.284 | 0.9714 |
| DWT c3 sn +FFT0.1 | 1 | 37.797 | 0.9591 | 0.0566 | 0.0811 | 0.6041 | 32.092 | 0.8979 | 37.298 | 0.9715 |
| DWT cband sn +FFT0.1 | 1 | 37.760 | 0.9589 | 0.0574 | 0.0818 | 0.6036 | 32.087 | 0.8979 | 37.283 | 0.9713 |
| DWT cband sn win +FFT0.1 | 1 | 37.779 | 0.9590 | 0.0551 | 0.0814 | 0.6128 | 32.102 | 0.8983 | 37.220 | 0.9712 |
| DWT c3 sn (rerun) | 1 | 37.802 | 0.9591 | 0.0565 | 0.0816 | 0.5996 | 32.095 | 0.8980 | 37.270 | 0.9714 |
| DWT c3 sn +FFT1.5 (full 1000, no resume) | 1 | 37.836 | 0.9591 | 0.0567 | 0.0805 | 0.6006 | 32.091 | 0.8980 | 37.337 | 0.9715 |
| low-pass +FFT1.5 | 1 | 37.828 | 0.9591 | 0.0562 | 0.0800 | 0.5957 | 32.104 | 0.8981 | **37.412** | **0.9717** |
| low-pass win +FFT1.5 | 1 | **37.864** | **0.9592** | 0.0547 | **0.0794** | 0.6089 | 32.126 | **0.8986** | 37.344 | 0.9715 |
| low-pass win (rerun) | 1 | 37.798 | 0.9590 | 0.0538 | 0.0816 | 0.6310 | 32.102 | 0.8983 | 37.153 | 0.9711 |
| low-pass | 2 | 37.767 | 0.9590 | 0.0568 | 0.0818 | 0.5934 | 32.090 | 0.8979 | 37.296 | 0.9714 |
| DWT c3 sn win | 2 | 37.768 | 0.9589 | 0.0540 | 0.0817 | 0.6305 | 32.096 | 0.8982 | 37.141 | 0.9710 |
| DWT cband sn win | 2 | 37.785 | 0.9589 | **0.0537** | 0.0817 | 0.6289 | 32.116 | 0.8984 | 37.171 | 0.9711 |
| DWT c3 sn win +FFT1.5 | 2 | 37.817 | 0.9591 | 0.0548 | 0.0802 | 0.6235 | 32.111 | 0.8984 | 37.246 | 0.9712 |
| DWT cband sn win +FFT1.5 | 2 | 37.817 | 0.9591 | **0.0537** | 0.0802 | 0.6247 | **32.129** | **0.8986** | 37.278 | 0.9714 |

## Seed pairs (same config, seeds 1 and 2; Set5 PSNR / bsds300 PSNR / manga109 PSNR)

| Config | Seed 1 | Seed 2 | Mean |
|---|---|---|---|
| low-pass | 37.763 / 32.078 / 37.292 | 37.767 / 32.090 / 37.296 | 37.765 / 32.084 / 37.294 |
| DWT c3 sn win | 37.787 / 32.093 / 37.171 | 37.768 / 32.096 / 37.141 | 37.778 / 32.094 / 37.156 |
| DWT cband sn win | 37.792 / 32.105 / 37.192 | 37.785 / 32.116 / 37.171 | 37.788 / 32.111 / 37.182 |
| DWT c3 sn win +FFT1.5 | 37.830 / 32.111 / 37.263 | 37.817 / 32.111 / 37.246 | 37.824 / 32.111 / 37.255 |
| DWT cband sn win +FFT1.5 | 37.828 / 32.120 / 37.283 | 37.817 / 32.129 / 37.278 | 37.823 / **32.125** / 37.281 |

## Conclusions

- **Highest single numbers.** Low-pass + window attention + FFT 1.5 (seed 1) has the best Set5 PSNR (37.864), Set5 DISTS (0.0794), bsds300 PSNR (32.126) and bsds300 SSIM (0.8986). It has one seed. Its Manga109 score (37.344 / 0.9715) is 0.068 dB below the best. Low-pass +FFT1.5 without window attention (seed 1, 37.828 on Set5) has the best Manga109 PSNR and SSIM (37.412 / 0.9717), followed by low-pass +FFT0.1 (37.366) and the Adam-reset DWT c3 sn +FFT1.5 run (37.352 / 0.9716). All three are single runs.
- **FFT loss is the most consistent gain, and the DWT split adds nothing on top of it.** Low-pass +FFT1.5 gives 37.828 against 37.763 for low-pass (+0.065 dB), while DWT c3 sn +FFT1.5 trained the full 1000 epochs gives 37.836 (+0.008 over the low-pass control, inside noise).
- **Window attention** lowers LPIPS (0.054 to 0.055 vs 0.0565) and raises the high-frequency power ratio (0.60 to 0.64 vs 0.59) at similar PSNR. Window attention with FFT1.5 on low-pass (37.864) beats the DWT window variants (37.828 / 37.830), although window attention alone costs about 0.08 to 0.14 dB on Manga109 (37.214 and 37.153 vs 37.292). With FFT1.5 the Manga109 cost shrinks but does not vanish: low-pass win +FFT1.5 scores 37.344, above low-pass (37.292) but 0.068 dB below low-pass +FFT1.5 without windows (37.412).
- **Among configs with two seeds,** cband sn win +FFT1.5 is the most consistent (best bsds300 PSNR in both seeds, 32.125 mean). Low-pass is still best on Manga109 line-art subband metrics.
- **Not conclusive.** Most seed-1 gaps are 0.01 to 0.08 dB against a 0.05 dB noise floor. Low-pass win (37.810) vs its rerun (37.798) differ by 0.012 with identical settings, and low-pass +FFT1.5 + window needs repeats before it is called the winner.
