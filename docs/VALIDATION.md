# Validation

All of these figures are measured; none is estimated or illustrative. To reproduce them:

- **Tests:** `cd backend && .venv/bin/python -m pytest -q` (253 tests; about 30 s on an Apple-silicon laptop).
- **Benchmark:** `scripts/benchmark.py` (see the [README](../README.md)).
- **Research-preview comparison:** `scripts/preview_rd.py`.

## Test suite

| file | tests | what it verifies |
|---|---:|---|
| `test_numerics.py` | 24 | The from-scratch FFT (radix-2/Bluestein) matches NumPy to 10⁻¹². The 2-D FFT equals a direct DFT. Parseval holds for the orthonormal FFT. The native DWT matches PyWavelets coefficient for coefficient. DCT matrices are orthonormal. |
| `test_roundtrip.py` | 42 | Full-retention float64 models of every invertible transform reproduce every image category exactly (< 10⁻⁹). Full float32 retention is lossless in 8 bits. The uint8 baseline is lossless. JPEG mode decodes its quantised coefficients. |
| `test_reconstruction.py` | 39 | Every method decodes every category. Quality is monotone in the budget. For orthonormal bases the decode error equals the discarded energy (Parseval). Progressive/partial decoding works. Seeded methods are reproducible. The CS measurement matrix is regenerated from its seed. Status labels match the registry. |
| `test_model.py` | 15 | The `qB` quantisation error stays within half a step. Float precisions behave as specified. Constant arrays quantise correctly. The bitmask and delta index codecs round-trip. Serialisation with nested children round-trips. Foreign archives and invalid labels are rejected. |
| `test_independence.py` | 6 | **Reconstruction independence.** An AST test confirms the decoder modules import no encoder, image I/O, pipeline or store code. Shared core modules never touch images. Wavelet, curves, hybrid and compressive-sensing models are decoded in a fresh Python process that receives only the archive path. |
| `test_geometry_metrics_image.py` | 55 | RDP keeps collinear points out and corners in. The Bézier fit recovers an exact cubic and respects its tolerance. Closed splines interpolate their knots. Chebyshev curves fit a circle. Edge chains are traced. Metrics match known values. Rate accounting is right. Upload validation, normalisation and 16-bit input work. Degenerate and constant inputs, and coarse quantisation, stay finite. The engine rejects non-finite models. Parameters are validated. |
| `test_curves_raster.py` | 11 | Half-pixel contour offset in both orientations, including degenerate 1-px strips. Polygon area coverage (exact areas, even–odd holes). Piecewise-constant images are reconstructed **exactly** by polylines. 1-px strips survive. Spline knots respect the tolerance on thin strips and circles. Spline regions follow thin structures. |
| `test_cache.py` | 8 | Cached and uncached encodes agree (coefficient count and MSE) for Fourier, wavelet, DCT, SVD, PCA, curves and hybrid in RGB, gray and YCbCr. The cache key depends on the array content, not a label. |
| `test_optimise_latex_export.py` | 24 | Pareto marking. The Lagrangian choice. Rate–distortion sweep and knee. Budget search meets reachable targets and reports unreachable ones. LaTeX, tables and JSON export for every method. CSV records. |
| `test_formula.py` | 23 | Exported formulas render to the model's own reconstruction (< 10⁻⁶ for float32, < 10⁻¹² for float64) for Fourier (RGB, YCbCr, gray), polynomial and RBF. Long sums are chunked. Unsupported exports are refused. Channel and colour-space rules hold. 12 kinds of unsafe or invalid input are rejected. Overflow is reported, not hidden. The examples render. The full HTTP loop (upload → model → formula → render) reproduces the archive's PSNR to 0.05 dB. |
| `test_api.py` | 3 | Health and catalogue. Upload validation. The full HTTP workflow: upload, analyses, encode, reconstruct, export in every format, JSON import reproducing the same image, and the compare, rate–distortion and search jobs. |
| `test_scoping.py` | 3 | Public-deployment scoping (`E2I_SCOPE_BY_CLIENT=1`): lists and deletes cover only what the requesting browser created (uploads, samples, saved formulas, imported models, and models of its images). Other browsers and requests without a valid id see nothing and get 404 on delete, while fetching by id still works. The ownership ledger stores a hash, never the cookie. |

The frontend type-checks with `npx tsc --noEmit`. Every page was also checked in a browser against the running backend.

## Regressions found and fixed

These bugs were found during validation. Each is now covered by a test.

1. **Transform-cache key collision.**
   - **Symptom:** YCbCr rate–distortion sweeps scored about 9.4 dB.
   - **Cause:** cache keys did not include the working-space array, so a YCbCr encode could reuse the RGB transform of the same image.
   - **Fix:** keys are now bound to a SHA-256 of the array (`EncodeContext.bind`). For example, Fourier at keep = 0.1 on the 256 px astronaut gives 29.1302 dB in YCbCr and 25.9097 dB in RGB, both cached and uncached.
   - **Test:** `test_cache.py`.
2. **Curve regions were half a pixel too small.**
   - **Cause:** contours traced through boundary-pixel centres, anti-aliased filling, and zero-area 1-px strips being dropped.
   - **Fix:** contours are offset by half a pixel, filled with exact coverage, and filtered by polygon area after the offset.
   - **Result:** axis-aligned piecewise-constant images are now reconstructed exactly, and 1-px strips are kept. Polyline, tolerance 0.5, no smoothing, 256 px: checkerboard 25.02 dB, geometric 28.42 dB.
   - **Test:** `test_curves_raster.py`.
3. **Spline curves ignored their tolerance.**
   - **Cause:** knots were only the RDP vertices, so a spline through the corners of a thin region ballooned (6 px overshoot on a 1-px strip).
   - **Fix:** knots are inserted adaptively until every contour point lies within the tolerance.
   - **Result** (spline, tolerance 0.5, no smoothing): checkerboard 7.82 → 25.19 dB, geometric 10.68 → 27.63 dB, astronaut 17.63 → 19.60 dB.
   - **Test:** `test_curves_raster.py`, which fails on the old fitter.

## Benchmark: equal budget, ~5% of coefficients

Full tables (PSNR, SSIM, archive bytes for all 10 samples): [results/compare_all_5pct_256px.md](results/compare_all_5pct_256px.md) and `.csv`. Selected PSNR values (dB, 256 px, RGB, 8-bit scoring):

| sample | Fourier | db4 | DCT 8×8 | SVD rank 6 | Patch PCA | Bézier regions |
|---|---:|---:|---:|---:|---:|---:|
| astronaut | 23.37 | 26.30 | 26.32 | 17.02 | 19.14 | 17.76 |
| camera | 25.77 | 30.20 | 30.35 | 20.99 | 23.54 | 21.12 |
| grass | 20.22 | 20.80 | 20.44 | 18.21 | 19.06 | 18.64 |
| zone_plate | 16.66 | 24.15 | 26.07 | 55.60 | 16.55 | 14.89 |
| geometric | 26.71 | 31.13 | 35.06 | 21.08 | 18.49 | 19.20 |
| gradient | 54.99 | 59.15 | 56.35 | 58.66 | 42.32 | 22.93 |

What the numbers show:

- **Photographs.** Block DCT and Daubechies wavelets are best at equal coefficient budgets. Global Fourier and low-rank SVD trail by 3–9 dB.
- **Zone plate.** It is exactly low rank. cos(a(x² + y²)) = cos(ax²)cos(ay²) − sin(ax²)sin(ay²) has rank 2 per channel, so SVD rank 6 reaches 55.6 dB while every fixed basis struggles.
- **Smooth gradients.** All transforms are near-perfect (> 54 dB). Curve regions are not (22.9 dB), because flat palette regions cannot represent a continuous ramp.
- **Bézier regions vs the lossless baseline.** On textures, the Bézier archive is *larger* than the lossless pixel baseline (grass: 217 KB vs 60 KB). Geometric representations are compact only for content made of shapes.

## Research-preview methods at equal size

Two methods are labelled *research preview*: block compressive sensing and sparse coding over an overcomplete DCT dictionary. Both are implemented and tested: their decoders regenerate the measurement matrix or dictionary from stored parameters and recover the image. As image representations, though, they are clearly beaten by a plain 8×8 block DCT given the same number of archive bytes.

To reproduce: `cd backend && .venv/bin/python scripts/preview_rd.py`. Setup: the 256 px astronaut, RGB, default parameters. The DCT reference comes from a measured DCT sweep (keep 0.005–0.4, 9 points), interpolated in log(bytes):

| method | setting | archive bytes | PSNR (dB) | DCT PSNR at same bytes | difference | decode (s) |
|---|---|---:|---:|---:|---:|---:|
| Compressive sensing | 10% measurements | 74,823 | 13.42 | 30.41 | −17.0 dB | 0.76 |
| Compressive sensing | 30% (default) | 219,269 | 22.02 | 41.84 | −19.8 dB | 0.92 |
| Compressive sensing | 50% | 362,792 | 26.14 | ≥ 46.98 | ≤ −20.8 dB | 0.99 |
| Sparse coding | 1 atom per patch | 10,821 | 17.82 | 18.51 | −0.7 dB | 0.00 |
| Sparse coding | 4 atoms | 49,616 | 24.74 | 27.55 | −2.8 dB | 0.00 |
| Sparse coding | 8 atoms | 100,745 | 28.88 | 32.86 | −4.0 dB | 0.00 |

The DCT decodes in a median 2.0 ms. The raw 8-bit image is 196,608 bytes. The 50% compressive-sensing archive is larger than every measured DCT archive, so its reference is a lower bound (≥).

Why compressive sensing loses:
- **It is built for sensors, not for compressing an image you already have.** Its advantage is at acquisition: a sensor records fewer measurements without knowing the scene. Here the encoder already has the image, so discarding which coefficients matter and asking a solver to rediscover them can only lose.
- **Its measurements don't compress.** Each one mixes a whole block, so they are dense floating-point values. At the default 30%, the archive is larger than the raw 8-bit image.
- **Decoding is slow and depends on settings.** Recovery (FISTA, 400 iterations) takes about 0.8–1.0 s, against 2 ms for the DCT. Its quality depends on the solver, λ and the iteration count, not just on the budget.

Why sparse coding loses:
- **The fixed dictionary adds little.** An overcomplete DCT dictionary (121 atoms for 8×8 patches) is barely more expressive than the 64 orthonormal DCT functions for natural images.
- **Each kept value costs more to store.** It needs an index into the larger dictionary.
- **The atom selection is greedy.** OMP picks atoms one at a time, which is not optimal for an overcomplete dictionary.
- **The gap widens with sparsity.** It grows from 0.7 dB at 1 atom to 4.0 dB at 8 atoms.

What would change the labels:
- **Sparse coding** could become competitive with a learned dictionary (e.g. K-SVD) and entropy-coded indices.
- **Compressive sensing** would improve with quantised measurements and stronger recovery priors, but it would still be dominated by storing the best coefficients directly. It is kept as a study of recoverability, not as a compressor.

These figures use default parameters without tuning. Tuning λ or iterations could narrow the gaps somewhat, but not the 17–20 dB gap for compressive sensing.

## Parameter sensitivity: curves

All rows use 256 px and RGB. Bytes are the measured archive size.

| sample | configuration | PSNR (dB) | SSIM | bytes |
|---|---|---:|---:|---:|
| checkerboard | Bézier, defaults (label smoothing 3, contour smoothing 1, tol 1) | 14.63 | 0.699 | 13011 |
| checkerboard | Bézier, label smoothing 0 | 18.99 | 0.906 | 15619 |
| checkerboard | polyline, no smoothing, tol 0.5 | 25.02 | 0.986 | 4559 |
| checkerboard | spline, no smoothing, tol 0.5 | 25.19 | 0.979 | 11469 |
| geometric | Bézier, defaults | 19.20 | 0.876 | 12162 |
| geometric | Bézier, label smoothing 0 | 26.00 | 0.962 | 14351 |
| geometric | polyline, no smoothing, tol 0.5 | 28.42 | 0.977 | 6458 |
| geometric | spline, no smoothing, tol 0.5 | 27.63 | 0.973 | 11831 |
| astronaut | Bézier, defaults | 17.76 | 0.589 | 64421 |
| astronaut | polyline, no smoothing, tol 0.5 | 19.39 | 0.696 | 47781 |
| astronaut | spline, no smoothing, tol 0.5 | 19.60 | 0.695 | 67838 |

The default median filter on the label map (label smoothing 3) erases 1–2 px structures, such as the anti-aliased grey lines between checkerboard squares. That costs 4–7 dB on synthetic images. The defaults are tuned for photographs and were left unchanged; the trade-off is documented here instead.

## Image ⇄ equation equivalence

For a 128 px astronaut Fourier model (5%, 1,248 terms in total, 72.8 KB of formula text):

- **Browser:** the formula rendered in Equation → Image scores 20.44 dB / SSIM 0.6136 / max |error| 0.6824, the same as the archive reconstruction.
- **Offline:** `python -m e2i.formula` and `python -m e2i.reconstruct.engine` produce 8-bit PNGs that differ in 0 pixels.

## Limitations

- **Entropy coding.** Archives use generic DEFLATE, not arithmetic coding. Absolute rates are higher than a tuned codec's but comparable across methods.
- **Boundary artefacts.** Ideal Fourier masks ring (Gibbs phenomenon). Periodic Fourier/DWT boundaries assume the image tiles.
- **Top-k optimality.** Top-k is MSE-optimal only for orthonormal bases. For biorthogonal wavelets and overcomplete dictionaries it is a heuristic.
- **Learnt bases.** SVD, PCA and dictionaries store their bases. For natural images they usually lose to fixed bases at equal bytes.
- **GMM.** Results depend on initialisation (seeded) and component count. Cost is O(N·K) per EM iteration.
- **Functional fits.** High-degree Legendre fits oscillate near the boundary (Runge). RBF conditioning worsens with width; ridge λ trades bias for stability.
- **Splines.** Deviation is bounded at the contour points, and between knots only approximately. Sharp corners need many knots.
- **Text formulas.** They exist only for Fourier, polynomial and RBF models, up to 20,000 terms. The formula evaluator is a whitelisting interpreter over NumPy, not a general computer-algebra system.
- **Solver limits.** LP basis pursuit is limited to 8×8 blocks and 6000 blocks. Thin-plate interpolation uses 32-neighbour local RBFs.
- **Measurement scope.** Memory figures trace NumPy allocations only. Timings include scheduling noise. `E2I_WORKER_MEMORY_MB` cannot be enforced on macOS.
