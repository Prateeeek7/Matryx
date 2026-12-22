# Methodology

This document describes what Equation2Image computes and how. Each section names the module that implements it. Methods are either **implemented** (tested numerically against independent references) or a **research preview** (working, tested for correctness, but not tuned for competitive compression). The status is also visible in the app (§8 and the method catalogue at `GET /api/methods`).

## 1. Pipeline and the independence contract

$$
\underbrace{I}_{\text{image}}\xrightarrow{\ \mathcal E\ }\underbrace{\theta}_{\text{archive bytes}}\xrightarrow{\ \mathcal D\ }\hat I,\qquad \mathcal D\ \text{has no access to } I
$$

1. **Normalisation** (`e2i/core/image.py`), done once per image:
   1. EXIF orientation is applied.
   2. Alpha is composited on white.
   3. 16-bit data is rescaled.
   4. The image is downsampled with Lanczos so that the longest side is ≤ `max_dim`. It is never upsampled.
   5. It is centre-cropped so that H and W are multiples of `align`, then stored as float64 in [0, 1].

   Every method then encodes this identical array.
2. **Colour** (`e2i/core/colour.py`): `rgb` (identity), `gray` (BT.601 luma), or `ycbcr` (full-range BT.601, chroma offset by ½). The transform is linear and exactly invertible.
3. **Encoding** (`e2i/transforms/*`, `e2i/pipeline.py`) writes a `MathModel`.
4. **Decoding** (`e2i/reconstruct/*`) receives only the archive bytes. It may import the model container, colour conversion, basis generators, curve geometry and sparse solvers. It may not import the encoders, image I/O, the pipeline or the store. Two tests enforce this:
   - `tests/test_independence.py` checks the imports with an AST test.
   - The same test also decodes in a fresh interpreter that is given only the archive path.

## 2. The model format

`e2i/core/model.py` defines the format. A model is a NumPy `.npz` (zip/DEFLATE) archive:

- **Header.** `__header__` is UTF-8 JSON stored as uint8. It holds: method, representation, shape, colour space, params, basis description, metadata (encodings, precisions, timings, software versions, seed, cache log) and format version.
- **Arrays.** Coefficients are stored under `a/<name>`.
- **Children.** Nested models (hybrids) are stored under `c/<child>/…`.
- **Value precision.** Values are kept as `float64`, `float32` or `float16`, or as `qB` (B ∈ {4, 6, 8, 10, 12, 16}): uniform scalar quantisation on [min, max] with 2ᴮ levels, where both end-points are exactly representable.
- **Index sets.** Sparse index sets are stored either as a packed occupancy bitmask or as first-order deltas in the narrowest unsigned dtype, whichever DEFLATEs smaller.
- **Rate.** Every reported rate is the **measured byte length of this archive**. Nothing is estimated.
- **Exports.** The same model can be exported as JSON (lossless, `e2i/export.py`), LaTeX, CSV, and, for three methods, as a plain-text formula (§10).

### Representation classes

The labels are *verified* at encode time (`pipeline.classify`) by decoding and comparing with the working image:

| class | criterion |
|---|---|
| exact numerical | max \|decode − image\| < 10⁻⁹ |
| lossless storage | decode rounds to the identical 8-bit image |
| lossy approximation | retained subsets and/or quantised values |
| geometric approximation | curves/regions; never claimed pixel-exact |

## 3. Frequency domain

**Fourier** (`transforms/fourier.py`). The stored coefficients are the orthonormal 2-D DFT, restricted to the rfft2 half-plane of real input:

$$
F_c(u,v)=\frac{1}{\sqrt{HW}}\sum_{y,x}f_c(x,y)\,e^{-2\pi i(uy/H+vx/W)},\qquad
f_c=\frac{1}{\sqrt{HW}}\sum_{(u,v)\in\mathcal K_c}m_{uv}\,|F_c|\cos\!\big(2\pi(\tfrac{uy}{H}+\tfrac{vx}{W})+\phi_c\big)
$$

- **Hermitian multiplicity.** m = 1 on the self-conjugate columns (v = 0, and v = W/2 for even W); otherwise m = 2.
- **Retention.** One of:
  - top-k by |F|·√m, which is MSE-optimal by Parseval;
  - an absolute threshold;
  - an energy fraction;
  - ideal radial low-, high- or band-pass masks.
- **Allocation.** Either global (one ranking over all channels) or an equal budget per channel.
- **FFT implementation.** NumPy's pocketfft is used. A from-scratch radix-2/Bluestein FFT is selectable and is tested against pocketfft to 10⁻¹².

**DCT** (`transforms/dct.py`). Orthonormal DCT-II, applied either in blocks of 4–64 or as one global transform:

$$
C(u,v)=\alpha_u\alpha_v\sum_{y,x}f(x,y)\cos\tfrac{\pi(2y+1)u}{2b}\cos\tfrac{\pi(2x+1)v}{2b}
$$

Retention is one of: top-k, threshold, energy, zonal (u + v < z), or JPEG integer quantisation. The JPEG mode uses the ITU-T T.81 Annex K tables scaled by the IJG quality rule, with 8×8 blocks.

## 4. Multiresolution

**Wavelets** (`transforms/wavelet.py`). A multi-level separable DWT with periodised boundaries, which makes it non-expansive and orthonormal for orthogonal families.

$$
f=\sum_{\mathbf k}a_{J,\mathbf k}\varphi_{J,\mathbf k}+\sum_{j=1}^{J}\sum_{o\in\{H,V,D\}}\sum_{\mathbf k}d^{o}_{j,\mathbf k}\psi^{o}_{j,\mathbf k}
$$

- **Families:** Haar, Daubechies db2–db8, Symlets and Coiflets. Biorthogonal 2.2 and 4.4 are included for comparison.
- **Thresholding:** hard or soft. The approximation band can optionally always be kept.
- **Partial reconstruction:** can use only the J′ coarsest detail levels.
- **Validation:** a native filter-bank implementation matches PyWavelets coefficient for coefficient.

## 5. Low rank

**SVD** (`transforms/lowrank.py`). The Eckart–Young optimal rank-k approximation, computed per channel:

$$
f^{(k)}_c=\textstyle\sum_{i\le k}\sigma_i\mathbf u_i\mathbf v_i^\top,\qquad \|f_c-f^{(k)}_c\|_F^2=\sum_{i>k}\sigma_i^2
$$

- **Rank selection:** a fixed rank, or the smallest rank that retains a given fraction of Σσ².
- **Storage:** k(H + W + 1) numbers per channel.

**Patch PCA** (Karhunen–Loève). Uses non-overlapping p×p×C patches, x_j ≈ μ + Σ_{k≤n} z_jk w_k. The learnt basis is stored together with the scores.

## 6. Statistical and functional models

These live in `transforms/functional.py`:

- **Gaussian mixture regression.** EM (seeded k-means initialisation) fits a joint mixture over (x, y, colour). The decoder evaluates E[colour | x, y]:

  $$\hat f(\mathbf s)=\sum_k\gamma_k(\mathbf s)\big[\boldsymbol\mu_{c,k}+\Sigma_{cs,k}\Sigma_{ss,k}^{-1}(\mathbf s-\boldsymbol\mu_{s,k})\big]$$

- **Gaussian RBF lattice.**
  - **Basis:** Gaussians on a lattice of k_y × k_x centres, $f(s,t)=\sum_{ab}w_{ab}\,g\!\big(\tfrac{t-c_a}{\sigma_y}\big)g\!\big(\tfrac{s-c_b}{\sigma_x}\big)$ with $g(u)=e^{-u^2/2}$.
  - **Centres and widths:** the centres are equispaced in [−1, 1], and σ = width × centre spacing.
  - **Fit:** separable ridge least squares, $W=\arg\min\|B_yWB_x^\top-F\|^2+\lambda\|W\|^2$, solved through the SVDs of the 1-D design matrices.
- **Legendre polynomials.** $f(s,t)=\sum_{ab}c_{ab}P_a(t)P_b(s)$ on pixel-centre coordinates s, t ∈ (−1, 1), fitted by separable least squares.
- **Piecewise polynomial.** An adaptive quadtree whose leaves are constant, planar or quadratic patches. Splitting continues until the RMS error is below a tolerance.
- **Spatial interpolation.**
  - Scattered samples are placed on a grid, at random, or adaptively by gradient.
  - The image is reconstructed by Delaunay-linear, Clough–Tocher cubic, nearest-neighbour or local thin-plate RBF interpolation (32 neighbours).

## 7. Geometric curves

These live in `transforms/curves.py` and `core/geometry.py`:

- **Region mode.** A seeded k-means palette produces a label map, which is median-filtered. OpenCV border following then traces outer contours and holes. Contours are smoothed with a Gaussian and then fitted.
- **Edge mode.** Canny edges (scikit-image, quantile hysteresis) are traced into 8-connected chains, which are then fitted.
- **Curve models.**
  - Schneider least-squares piecewise cubic Bézier with Newton–Raphson reparameterisation; the maximum error equals the tolerance.
  - Interpolating cubic splines, chord-length parameterised and periodic when the curve is closed. The knots start at the Ramer–Douglas–Peucker vertices. In every span where the spline strays more than the tolerance from the contour, the worst-fitting contour point is inserted as a new knot, and this repeats until the tolerance holds. Without this refinement, a spline through only the corners of a 1-px strip balloons into an ellipse (this happened before the fix).
  - Chebyshev polynomials x(t), y(t).
  - RDP polylines.

$$
\mathbf B(t)=(1-t)^3\mathbf P_0+3(1-t)^2t\,\mathbf P_1+3(1-t)t^2\,\mathbf P_2+t^3\mathbf P_3
$$

**Pixel-exact geometry for regions.** Traced boundaries pass through the *centres* of boundary pixels. Each contour is therefore offset by half a pixel to the pixel-edge outline (`offset_closed`):
- Mitred joins, limited to 4×.
- Square caps at reversals, so 1-px strips survive.
- The offset side is fixed by OpenCV's travel direction, so outer contours grow and holes shrink.

The decoder fills regions in painter's order with exact area coverage (`polygon_coverage`): even–odd scanline filling on a supersampled grid, then box averaging. With polylines and no smoothing, piecewise-constant images made of axis-aligned regions are reproduced exactly (tested).

## 8. Research preview: sparsity and compressive sensing

These live in `transforms/sparse.py`:

$$
\mathbf y=\Phi\mathbf x,\qquad \hat{\boldsymbol\alpha}=\arg\min\tfrac12\|\Phi\Psi\boldsymbol\alpha-\mathbf y\|_2^2+\lambda\|\boldsymbol\alpha\|_1\quad\text{or}\quad\min\|\boldsymbol\alpha\|_1\ \text{s.t.}\ \Phi\Psi\boldsymbol\alpha=\mathbf y
$$

- **Block CS.** Each block stores m Gaussian measurements plus the seed of Φ. The decoder regenerates Φ and recovers the block with FISTA, OMP or LP basis pursuit (HiGHS; 8×8 blocks only).
- **Sparse coding.** OMP or L1 (FISTA) codes over an overcomplete separable DCT dictionary, which the decoder regenerates.
- **Caveat.** Dense float measurements are expensive in bytes. These modules study whether an image can be recovered; they are not competitive compressors.

## 9. Hybrids and optimisation

**Hybrid** (`pipeline._encode_hybrid`): $f=f_{\text{base}}+f_{\text{residual}}$.
1. Any base model is encoded and decoded.
2. The residual is modelled by a linear transform: Fourier, wavelet, DCT, SVD, PCA or sparse coding.
3. Both children are stored in one archive and decoded independently.

**Optimisation** (`e2i/optimise/engine.py`). Every evaluation is a full encode → serialise → decode-from-bytes → measure cycle.
- **Rate–distortion sweeps.** Each method is evaluated over its budget grid. The Pareto front (fewer bytes, higher quality) is marked, and its knee is found as the point farthest from the chord in log-rate.
- **Target search.** Bisection on the budget parameter, at most 14 evaluations by default. It finds either the smallest model that meets a quality target (PSNR, SSIM, MSE, RMSE, MAE), or the best quality within a rate budget (bytes, bpp, compression ratio). Every evaluation is returned, so the monotonicity assumption can be checked.
- **Allocation study.** Compares one global top-k across channels with an equal per-channel budget, for Fourier, wavelet and DCT.
- **Lagrangian choice.** $\arg\min_r D(r)+\lambda R(r)$ with D = MSE and R = bits per pixel.

**Transform cache** (`e2i/core/cache.py`). An in-memory LRU plus disk npz cache of full transforms. Keys are bound to the method, the relevant parameters and a SHA-256 of the *working-space array* (`EncodeContext.bind`). Cached and uncached encodes are tested to agree across all colour spaces (`tests/test_cache.py`).

## 10. Image ⇄ equation: the formula language

This lives in `e2i/formula.py`.

**Export.** Fourier, Legendre-polynomial and Gaussian-RBF models are written out in full as a small program. There is one term per stored coefficient. float32 values are printed to 9 significant digits and float64 to 17, which round-trips them exactly. For example:

```
# @size 128x128
R = 0.555243015 + 0.149065087*cos(2*pi*(-j/128 + i/128) - 2.94338487) + …
G = …
B = …
```

Fourier frequencies above H/2 are written as signed frequencies (u − H). This is identical at integer rows, because the shift is a whole period. Sums longer than 400 terms are split over helper lines (`R_1 = …`, `R = R_1 + R_2 + …`), and text export is capped at 20,000 terms. Other methods (wavelets, block DCT, SVD, curves, …) have no compact closed form in x and y; their complete equation is the `.json`/`.npz` file.

**Language.**
- **Program.** Lines of `name = expression`. Output channels are `R, G, B`, `Y, Cb, Cr` (BT.601, as used by the encoders) or a single `f`. A single bare expression means `f = …`, and `# @size WxH` sets the raster.
- **Variables.**

  | variable | meaning |
  |---|---|
  | `i`, `j` | column and row index |
  | `x = (i+½)/W`, `y = (j+½)/H` | pixel-centre position in (0, 1) |
  | `s = 2x−1`, `t = 2y−1` | the same position in (−1, 1) |
  | `r`, `theta` | polar coordinates of (s, t) |
  | `W`, `H` | raster width and height |
  | `pi`, `e` | constants |

- **Functions.** NumPy elementwise functions (trigonometric, hyperbolic, exp/log, sqrt, abs, floor/ceil, sign, min/max, clip, where, hypot, mod, step), `gauss(u) = exp(−u²/2)` and the Legendre polynomial `P(k, u)` with k = 0…200.

**Safety.** Text is parsed with Python's `ast` and evaluated by a whitelisting interpreter. It allows only arithmetic, single comparisons, numeric constants, the variables and functions above, and assignments to new names. Attribute access, strings, subscripts, lambdas, keyword arguments, imports and every other construct are rejected with a line number. The caps are 3 MB of text, 800,000 syntax nodes and 1024 px per side. Rendering runs in the worker pool under the task timeout, and arithmetic overflow becomes non-finite values, which are counted and reported.

**Honest display.** Values are intensities. They are clipped to [0, 1], or linearly stretched on request. The response reports the raw range, the fraction of samples outside [0, 1] and the fraction that are non-finite.

**Equivalence.** The rendered formula equals the archive decode to 10⁻⁶ (float32) or 10⁻¹² (float64). The 8-bit images from `python -m e2i.formula` and `python -m e2i.reconstruct.engine` are identical (`tests/test_formula.py`).

## 11. Metrics and rate

These live in `e2i/core/metrics.py`:

$$
\mathrm{MSE}=\tfrac1N\|I-\hat I\|_2^2,\quad \mathrm{PSNR}=10\log_{10}\tfrac{1}{\mathrm{MSE}},\quad \mathrm{MAE}=\tfrac1N\|I-\hat I\|_1,\quad \mathrm{CR}=\frac{HWC}{|\text{archive}|},\quad \mathrm{bpp}=\frac{8\,|\text{archive}|}{HW}
$$

- **Rounding.** Both images are rounded to 8 bits before scoring, because that is what an exported image contains.
- **SSIM.** Follows Wang et al. (2004): an 11×11 Gaussian window with σ = 1.5, K₁ = 0.01 and K₂ = 0.03, averaged over channels.
- **Perfect reconstruction.** PSNR is reported as ∞, never as a large finite number.
- **Coefficient counts.** "Stored numbers" counts every stored scalar; complex values count twice. Occupancy bitmaps are side information: they are counted in the bytes, not in the coefficient count.
- **Timing and memory.** Timings are wall-clock in worker processes. Memory figures trace NumPy allocations only.
