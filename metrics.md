# Metrics

Every metric the project reports, what it measures, how it is computed here, and which way is better.
The code is in `utils.py` (PSNR, SSIM) and `metrics_freq.py` (everything else). Metric names below match the
columns of `final_results/x2/metrics_set5_all_runs.csv`.

## Conventions

- **Y channel.** PSNR, SSIM and all the frequency metrics except LPIPS and DISTS are computed on the luma (Y)
  channel of the YCbCr conversion, quantised to 8 bits (0-255). This is the usual SR benchmark protocol.
- **Border shave.** A border of `scale` pixels is cropped from both images before scoring.
- **Perceptual metrics** (LPIPS, DISTS) use the RGB image instead.
- **Means.** Each test set reports the mean over its images. `final_results/x2/` tables use Set5.
- **SR vs HR.** `sr` is the network output, `hr` the ground-truth high-resolution image.
- **Direction.** Arrows mark which direction is better: ↑ higher, ↓ lower, → closer to a target value.

## Pixel-fidelity metrics

### PSNR, Peak Signal-to-Noise Ratio (dB, ↑)

```
PSNR = 10 · log10( 255² / MSE(sr, hr) )
```

The log of peak signal power over mean squared error. +0.1 dB is roughly 2.3% less MSE. It is the main
headline number, but it only measures average per-pixel error. A blurry output can score high, because blur
is a safe guess where detail is uncertain. The project's DWT gains are about 0.01-0.15 dB, which is why
single-seed differences are hard to trust.

### SSIM, Structural Similarity (0-1, ↑)

Compares local windows of the two images on three things: luminance (mean), contrast (variance) and structure
(covariance):

```
SSIM = (2·μx·μy + C1)(2·σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2))
```

The mean over all windows is the score. It is more sensitive to edges and texture than PSNR, but it
saturates near 1 for good SR, so differences show up in the third or fourth decimal.

## Subband metrics (wavelet domain)

Both images get a one-level 2-D discrete wavelet transform (DWT). The result is four quarter-size subbands:

| Band | Content |
|---|---|
| `LL` | Low-pass approximation, a smaller blurred copy of the image |
| `LH` | Horizontal detail (pywt `cH`), i.e. horizontal edges |
| `HL` | Vertical detail (pywt `cV`), i.e. vertical edges |
| `HH` | Diagonal detail (pywt `cD`), i.e. corners and fine texture |

Three wavelets are used: `haar`, `db2` and `bior2.2` (in column names, `bior22`). The model itself uses Haar, so
scoring with the other two guards against a result that only looks good under Haar. The transform uses
periodization mode, which makes Haar and db2 orthonormal, so errors are not distorted by the transform.

### `sb_<wavelet>_<band>`: subband PSNR (dB, ↑)

PSNR of the SR subband against the HR subband, using the same 255 peak. The HH band holds very little
energy, so its PSNR is high (about 39-43 dB here) even when the band is poorly reconstructed. Compare it
across runs, not against LL.

### `sbrel_<wavelet>_<band>`: subband relative error (↓)

```
sbrel = ||SR_band − HR_band||² / ||HR_band||²
```

1.0 means the band is as wrong as predicting zeros. It normalises by the band's own energy, so the weak HH
band is not drowned out by LL. This is the better metric for the question "did we recover the high-frequency
content?".

## Spectrum metrics (Fourier domain)

The image is Hann-windowed and mean-subtracted, then a 2-D FFT is taken and its power spectrum is averaged
over 8 concentric rings. Ring 0 is the lowest frequencies and ring 7 reaches Nyquist, the highest
representable frequency. Corners beyond Nyquist are ignored.

### `psd_r0` … `psd_r7`: radial power ratio (→ 1)

Power in each ring for SR divided by power for HR. 1 is ideal. Below 1 means the band is smoothed away, which
is the typical failure of an L1-trained network at the high rings. Above 1 means the SR image has too much
energy there, for example ringing or noise.

### `psd_hf_ratio` (→ 1)

The same ratio over the upper half of the range (rings 4-7), summed first. One number for "how much
high-frequency power survived". Values of 0.6 on Set5 mean about 40% of the HR image's high-frequency power
is missing.

### `psd_lsd`: log-spectral distance (dB, ↓)

```
LSD = sqrt( mean over rings of (10·log10(P_sr / P_hr))² )
```

The RMS gap in decibels between the two spectra across the 8 rings. It penalises under- and over-shooting
symmetrically, so one bad ring cannot hide behind the others.

## Edge and gradient metrics

### `hfen`: High-Frequency Error Norm (↓)

```
HFEN = ||LoG(sr) − LoG(hr)|| / ||LoG(hr)||,   sigma = 1.5
```

Applies a Laplacian-of-Gaussian filter to both images, which responds to edges and fine detail, and takes the
relative L2 distance. 0 means identical edge detail.

### `gmsd`: Gradient Magnitude Similarity Deviation (↓)

Following Xue et al. (2014). Both images are 2×2 average-pooled, and Prewitt gradient magnitudes `m1`, `m2` are
computed. The per-pixel similarity map is

```
GMS = (2·m1·m2 + c) / (m1² + m2² + c),   c = 170
```

and GMSD is the standard deviation of that map. 0 means the gradients match everywhere. Using the deviation
rather than the mean means it detects local distortions that average out.

## Perceptual metrics

These run on RGB images with pretrained networks, so they reflect learned features rather than a formula. They
need the optional packages `lpips` and `DISTS_pytorch`. If a package or its weights are missing, that metric is
dropped with a warning and the run continues.

### `lpips`: Learned Perceptual Image Patch Similarity (↓)

Zhang et al. (2018). Distance between deep features (AlexNet here) of the two images, with learned per-channel
weights. 0 means identical. It tracks human similarity judgements better than PSNR, especially for texture.

### `dists`: Deep Image Structure and Texture Similarity (↓)

Ding et al. (2022). Deep (VGG) feature distance that separates structure (spatial correlation) from texture
(feature means), so it tolerates resampled but visually equivalent texture. 0 means identical.

## Reading the numbers together

- PSNR and SSIM answer "is each pixel close?". If they rise while `psd_hf_ratio` and `hfen` do not, the model
  is mostly improving smooth regions.
- `sbrel_*_HH` and `psd_r4..r7` answer "is the fine detail back?". FFT-loss and DWT variants target these.
- `lpips` and `dists` answer "does it look right?" and can disagree with PSNR in either direction.
- At about 0.01 dB differences, with one seed per run, treat the ordering as suggestive. Check that several
  metrics move together before calling it a real effect.

## References

- Wang et al., "Image Quality Assessment: From Error Visibility to Structural Similarity," IEEE TIP, 2004 (SSIM).
- Xue et al., "Gradient Magnitude Similarity Deviation: A Highly Efficient Perceptual Image Quality Index," IEEE TIP, 2014 (GMSD).
- Ravishankar and Bresler, "MR Image Reconstruction From Highly Undersampled k-Space Data by Dictionary Learning," IEEE TMI, 2011 (HFEN).
- Zhang et al., "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric," CVPR 2018 (LPIPS).
- Ding et al., "Image Quality Assessment: Unifying Structure and Texture Similarity," IEEE TPAMI, 2022 (DISTS).
- Mallat, "A Theory for Multiresolution Signal Decomposition: The Wavelet Representation," IEEE TPAMI, 1989 (DWT).
