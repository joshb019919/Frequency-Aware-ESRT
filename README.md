# ESRT
Efficient Transformer for Single Image
Super-Resolution

## Frequency-Aware ESRT: experiment status (CSC725)

×2, 1000 epochs each. How to run: `FFT_EXPERIMENTS.md`. Results: `final_results/x2/<config>/` (x2) and `final_results/x4/<run>/` (x4), table: `python scripts/summarize_results.py`.

| Experiment | Config(s) | Script | GPU | Status |
|---|---|---|---|---|
| B1/B2 bilinear, bicubic | `bilinear`, `bicubic` | `scripts/run_baselines.sh` | – | ✅ done |
| V0 ESRT | `lowpass` | (committed) | – | ✅ done |
| V2 DWT | `dwt_c1_gr1_norm`, `dwt_c3_gr1_skipnorm`, `dwt_cband_gr1_skipnorm` | (committed) | – | ✅ done |
| V1 FFT loss, λ sweep | `lowpass_fl0.01`, `lowpass_fl0.05`, `lowpass_fl0.1` | `scripts/run_fft.sh` | 0, 1 | ✅ done, best λ = 0.1 |
| Window attention | `lowpass_win` | `scripts/run_window.sh` | 0 | ✅ done |
| DWT + window | `dwt_cband_gr1_skipnorm_win` | `scripts/run_dwt_window.sh` | 1 | ✅ done |
| V3 DWT + FFT | `dwt_*_fl0.1` (3 variants) | `scripts/run_dwt_fft.sh` | 0 | ⏳ c1, c3 done; cband not in `final_results/x2/` yet |
| FFT + window | `lowpass_fl0.1_win` | `scripts/run_fft_window.sh` | 1 | ✅ done |
| V4 DWT + FFT + window | `dwt_cband_gr1_skipnorm_fl0.1_win` | `scripts/run_dwt_fft_window.sh` | 1 | ✅ done |

PSNR (dB, Y channel) so far, Δ vs `lowpass` in brackets:

| Config | Set5 | Set14 | BSDS300 | Manga109 |
|---|---|---|---|---|
| bicubic | 33.639 | 30.312 | 29.547 | – |
| lowpass (V0) | 37.763 | 33.487 | 32.078 | 37.292 |
| lowpass_win | 37.809 (+0.046) | 33.465 (−0.022) | 32.096 (+0.018) | – |
| lowpass_fl0.1_win | 37.814 (+0.051) | 33.460 (−0.027) | 32.099 (+0.022) | – |
| lowpass_fl0.01 | 37.763 (−0.001) | 33.441 (−0.047) | 32.077 (−0.001) | – |
| lowpass_fl0.05 | 37.776 (+0.013) | 33.459 (−0.028) | 32.075 (−0.002) | – |
| lowpass_fl0.1 | 37.791 (+0.028) | 33.485 (−0.002) | 32.081 (+0.003) | – |
| dwt_c1_gr1_norm | 37.773 (+0.010) | 33.446 (−0.041) | 32.082 (+0.004) | 37.299 (+0.008) |
| dwt_c1_gr1_norm_fl0.1 | 37.748 (−0.015) | 33.456 (−0.031) | 32.083 (+0.005) | – |
| dwt_c3_gr1_skipnorm | 37.802 (+0.039) | 33.452 (−0.035) | 32.074 (−0.004) | 37.279 (−0.012) |
| dwt_c3_gr1_skipnorm_fl0.1 | 37.798 (+0.035) | 33.465 (−0.022) | 32.092 (+0.014) | – |
| dwt_cband_gr1_skipnorm | 37.765 (+0.002) | 33.464 (−0.023) | 32.083 (+0.006) | 37.304 (+0.012) |
| dwt_cband_gr1_skipnorm_win | 37.820 (+0.056) | 33.444 (−0.043) | 32.100 (+0.023) | – |
| dwt_cband_gr1_skipnorm_fl0.1_win (V4) | 37.778 (+0.015) | 33.465 (−0.022) | 32.102 (+0.024) | – |

PSNR differences are all within a few hundredths of a dB. The one consistent signal is **window attention and LPIPS** (lower is better):

| Config | LPIPS Set5 | LPIPS Set14 | LPIPS BSDS300 |
|---|---|---|---|
| lowpass | 0.0565 | 0.0967 | 0.1463 |
| lowpass_fl0.1 | 0.0565 | 0.0990 | 0.1467 |
| dwt_cband_gr1_skipnorm | 0.0561 | 0.0981 | 0.1472 |
| lowpass_win | 0.0547 | 0.0948 | 0.1413 |
| lowpass_fl0.1_win | 0.0555 | 0.0946 | 0.1424 |
| dwt_cband_gr1_skipnorm_win | 0.0546 | 0.0939 | 0.1389 |
| dwt_cband_gr1_skipnorm_fl0.1_win | 0.0551 | 0.0943 | 0.1398 |

Every window model has lower LPIPS than every non-window model on every set (BSDS300: −3 to −5 %), and every window model is above lowpass in PSNR on Set5 and BSDS300 (BSDS300 +0.02 dB, more than any non-window model). The FFT loss and DWT alone change neither PSNR nor LPIPS.

## Update
#######22.03.17########

The result images of our method are collected in fold "/result".



## Environment
*  pytorch >=1.0
* python 3.6
* numpy



## Model
<p align="center">
    <img src="figs/esrt.png" width="960"> <br />
    <em> The overall architecture of the proposed Efficient SR Transformer (ESRT). </em>
</p>
<p align="center">
    <img src="figs/EMHA.png" width="960"> <br />
    <em> Efficient Transformer and Efficient Multi-Head Attention. </em>
</p>

## Train
* dataset: DIV2K
* prepare

  Like [IMDN](https://github.com/Zheng222/IMDN), convert png files in  DIV2K to npy files:
  ```python
  python scripts/png2npy.py --pathFrom /path/to/DIV2K/ --pathTo /path/to/DIV2K_decoded/
  ```
* Training
```shell
python train.py --scale 2 --patch_size 96
python train.py --scale 3 --patch_size 144
python train.py --scale 4 --patch_size 192
```
If you want a better result, use 128/192/256 patch_size for each scale.

## Test
Example:

* test B100 X4
```shell
python test.py --is_y --test_hr_folder dataset/benchmark/B100/HR/ --test_lr_folder dataset/benchmark/B100/LR_bicubic/X4/ --output_folder results/B100/x4 --checkpoint experiment/checkpoint/x4/epoch_990.pth --upscale_factor 4
```

## Visual comparison
<p align="center">
    <img src="figs/visual images-v2.png" width="960"> <br />
    <em> The visual comparison. </em>
</p>
