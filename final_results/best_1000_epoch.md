# Best 1000-epoch configuration

**Winner: DWT cband skip+norm + window attention + FFT-L1 weight 1.5 ("cband+Win+FFT1.5").** It is the most consistent across sets, but its margin over low-pass is small. Its one clear win is bsds300 PSNR.

Source: 2-seed means from `seed_averaged.md`; the last column is the best single-seed run from `finals.md` (seed 1 only). x2 super-resolution, Y channel. **Bold** = best value in the row (higher is better for PSNR/SSIM; lower for LPIPS, DISTS, `sbrel_*`; `psd_hf_ratio` closer to 1, i.e. higher here).

| Metric | Lowpass | c3+Win | cband+Win | c3+Win+FFT1.5 | **cband+Win+FFT1.5** | c3 sn +FFT1.5 (split attn, seed 1, resumed) |
|---|---:|---:|---:|---:|---:|---:|
| Seeds | 2 | 2 | 2 | 2 | 2 | 1 |
| Set5 PSNR | 37.765 | 37.778 | 37.788 | 37.824 | 37.823 | **37.840** |
| Set5 SSIM | 0.9589 | 0.9589 | 0.9589 | 0.9591 | 0.9591 | **0.9592** |
| Set5 LPIPS ↓ | 0.0567 | 0.0548 | **0.0541** | 0.0550 | 0.0544 | 0.0563 |
| Set5 DISTS ↓ | 0.0819 | 0.0816 | 0.0818 | 0.0804 | **0.0803** | 0.0805 |
| Set5 psd_hf_ratio | 0.5927 | 0.6172 | **0.6322** | 0.6205 | 0.6212 | 0.5987 |
| Set14 PSNR | 32.156 | **32.170** | 32.154 | 32.139 | 32.167 | – |
| bsds300 PSNR | 32.084 | 32.094 | 32.111 | 32.111 | **32.125** | 32.099 |
| bsds300 SSIM | 0.8978 | 0.8981 | 0.8984 | 0.8984 | **0.8985** | 0.8981 |
| manga109 PSNR | 37.294 | 37.156 | 37.181 | 37.254 | 37.281 | **37.352** |
| manga109 SSIM | 0.9714 | 0.9710 | 0.9711 | 0.9713 | 0.9714 | **0.9716** |
| manga109 LPIPS ↓ | 0.0248 | **0.0230** | **0.0230** | 0.0237 | 0.0235 | – |
| manga109 psd_hf_ratio | 0.7852 | 0.8292 | **0.8345** | 0.8157 | 0.8090 | – |
| manga109 sbrel_haar_HH ↓ | **0.4057** | 0.4266 | 0.4253 | 0.4136 | 0.4108 | – |

## Reasoning

- **Gaps are small.** `noise.md` puts Set5 PSNR replicate noise at about 0.05 dB; the Set5 spread among the top configs is 0.02 to 0.08 dB, so Set5 PSNR does not separate them.
- **Few rows beat the noise threshold.** In the seed-averaged analysis, only 2 rows on Set5 (cband+Win), 1 on Set14 (low-pass), 2 on bsds300 (cband+Win+FFT) and 2 on manga109 (cband+Win+FFT) show one config beating all others by more than the noise threshold.
- **Low-pass is better on manga109 line-art fidelity.** It has 11 clear wins there (high-band `sb_*` / `sbrel_*` rows). Window attention loses 0.1 to 0.14 dB manga109 PSNR against it; FFT-L1 recovers most of that.
- **Why cband+Win+FFT1.5.** Within 0.02 dB of the best on Set5, best on bsds300 (clear wins), best Set5 DISTS, second on manga109 PSNR among the seed-averaged configs, and better LPIPS and high-frequency power ratio than low-pass. c3+Win+FFT1.5 is essentially tied, so the choice between them is arguable.
- **Why not the seed-1 column.** DWT c3 sn +FFT1.5 (split attention) tops raw Set5 and manga109 PSNR/SSIM and wins 17 of 40 Set5 metrics, but it has one seed and was trained 500 epochs, then 500 more with the Adam state reset. Seeds 2 to 4 would settle it.
- **Set14 caveat.** The second machine's Set14 is a different image set, so Set14 is only compared among runs on this machine. The c3 sn +FFT1.5 run has no Set14 score.

**Bottom line:** cband+Win+FFT1.5 gives a small but consistent gain, improving perceptual and high-frequency metrics and bsds300 PSNR without losing Set5. Low-pass is still better on manga109 line-art detail.
