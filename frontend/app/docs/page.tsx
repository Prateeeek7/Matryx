"use client";

import Tex from "@/components/Tex";
import { PageHeader, Panel } from "@/components/ui";

const S = String.raw;

// Measured by backend/scripts/preview_rd.py (astronaut, 256 px, RGB, default parameters); see docs/VALIDATION.md.
const PREVIEW_RD: string[][] = [
  ["Compressive sensing", "10% measurements", "74,823", "13.42", "30.41", "−17.0 dB", "0.76"],
  ["Compressive sensing", "30% (default)", "219,269", "22.02", "41.84", "−19.8 dB", "0.92"],
  ["Compressive sensing", "50%", "362,792", "26.14", "≥ 46.98", "≤ −20.8 dB", "0.99"],
  ["Sparse coding", "1 atom per patch", "10,821", "17.82", "18.51", "−0.7 dB", "0.00"],
  ["Sparse coding", "4 atoms", "49,616", "24.74", "27.55", "−2.8 dB", "0.00"],
  ["Sparse coding", "8 atoms", "100,745", "28.88", "32.86", "−4.0 dB", "0.00"],
];

const SECTIONS: { id: string; title: string; body: React.ReactNode }[] = [
  {
    id: "pipeline",
    title: "Pipeline and the independence contract",
    body: (
      <>
        <p>
          An image is normalised once (Lanczos downsampling to the working size, centre crop to the alignment, float64 in [0, 1]) and every method encodes that identical array, optionally after an exactly invertible
          BT.601 colour transform. The encoder writes a <span className="num">MathModel</span>: method, basis description, transformation parameters, quantisation tables, coefficient arrays and metadata, serialised as a
          NumPy <span className="num">.npz</span> archive.
        </p>
        <p>
          The reconstruction engine (<span className="num">e2i/reconstruct</span>) receives only those bytes. It may import the model container, colour conversion, basis generators, curve geometry and sparse solvers; it
          may not import encoders, image I/O, the pipeline or the store. This is enforced by an AST import test and by decoding in a fresh isolated interpreter given only the archive path.
        </p>
        <Tex tex={S`\underbrace{I}_{\text{image}}\xrightarrow{\ \mathcal E\ }\underbrace{\theta}_{\text{archive bytes}}\xrightarrow{\ \mathcal D\ }\hat I,\qquad \mathcal D\ \text{has no access to } I`} />
      </>
    ),
  },
  {
    id: "classes",
    title: "Representation classes",
    body: (
      <>
        <p>Labels are verified at encode time by decoding the model and comparing with the working image, not asserted:</p>
        <ul className="ml-4 list-disc space-y-1">
          <li>
            <b>exact numerical</b> — max |decode − image| &lt; 10⁻⁹ (float64 coefficients of an invertible transform).
          </li>
          <li>
            <b>lossless storage</b> — decode rounds to the identical 8-bit image (e.g. full float32 coefficient sets, the uint8 pixel baseline).
          </li>
          <li>
            <b>lossy approximation</b> — retained subsets and/or quantised values.
          </li>
          <li>
            <b>geometric approximation</b> — curves and regions; never claimed to be pixel-exact.
          </li>
        </ul>
        <p>A complete numerical pixel representation is a baseline. Compression ratios are always relative to the 8-bit raster (H·W·C bytes) and computed from the measured archive length.</p>
      </>
    ),
  },
  {
    id: "fourier",
    title: "Fourier domain",
    body: (
      <>
        <Tex tex={S`F_c(u,v)=\frac{1}{\sqrt{HW}}\sum_{y,x}f_c(x,y)e^{-2\pi i(uy/H+vx/W)},\qquad f_c=\frac{1}{\sqrt{HW}}\sum_{(u,v)\in\mathcal K_c}m_{uv}|F_c|\cos\big(2\pi(\tfrac{uy}{H}+\tfrac{vx}{W})+\phi_c\big)`} />
        <p>
          Real input: only the rfft2 half-plane is stored; Hermitian symmetry supplies the rest (<Tex display={false} tex={S`m_{uv}\in\{1,2\}`} />
          ). Retention: top-k by |F|·√m (MSE-optimal by Parseval), absolute threshold, energy fraction, or ideal radial low/high/band-pass masks. Allocation across channels can be global (one budget) or per channel. The
          FFT is NumPy&apos;s pocketfft; a from-scratch radix-2 / Bluestein FFT is selectable and tested against it to 10⁻¹².
        </p>
      </>
    ),
  },
  {
    id: "wavelet",
    title: "Wavelet domain",
    body: (
      <>
        <Tex tex={S`f=\sum_{\mathbf k}a_{J,\mathbf k}\varphi_{J,\mathbf k}+\sum_{j=1}^{J}\sum_{o\in\{H,V,D\}}\sum_{\mathbf k}d^o_{j,\mathbf k}\psi^o_{j,\mathbf k}`} />
        <p>
          Multi-level separable DWT with periodised boundaries (non-expansive, orthonormal for orthogonal families): Haar, Daubechies db2–db8, Symlets, Coiflets; biorthogonal 2.2 / 4.4 for comparison. Hard or soft
          thresholding, approximation band optionally always kept. Multi-level reconstruction can include only the J′ coarsest detail levels. A native filter-bank implementation matches PyWavelets
          coefficient-for-coefficient.
        </p>
      </>
    ),
  },
  {
    id: "dct",
    title: "Discrete cosine transform",
    body: (
      <>
        <Tex tex={S`C(u,v)=\alpha_u\alpha_v\sum_{y,x}f(x,y)\cos\frac{\pi(2y+1)u}{2b}\cos\frac{\pi(2x+1)v}{2b}`} />
        <p>Block sizes 4–64 or one global DCT. Retention: top-k, threshold, energy, zonal (u+v&lt;z), or JPEG integer quantisation with the ITU-T T.81 Annex K tables scaled by the IJG quality rule (block 8).</p>
      </>
    ),
  },
  {
    id: "lowrank",
    title: "SVD, PCA",
    body: (
      <>
        <Tex tex={S`f_c^{(k)}=\sum_{i\le k}\sigma_i\mathbf u_i\mathbf v_i^\top,\quad \|f_c-f_c^{(k)}\|_F^2=\sum_{i>k}\sigma_i^2;\qquad \mathbf x_j\approx\boldsymbol\mu+\textstyle\sum_{k\le n}z_{jk}\mathbf w_k`} />
        <p>
          SVD stores U<sub>k</sub>, Σ<sub>k</sub>, V<sub>k</sub> per channel (k(H+W+1) numbers): compact only for low ranks. Patch PCA (Karhunen–Loève) learns the basis from non-overlapping p×p×C patches and must store
          that basis as well as the scores.
        </p>
      </>
    ),
  },
  {
    id: "functional",
    title: "Statistical and functional models",
    body: (
      <>
        <Tex tex={S`\hat f(\mathbf s)=\sum_k\gamma_k(\mathbf s)\big[\boldsymbol\mu_{c,k}+\Sigma_{cs,k}\Sigma_{ss,k}^{-1}(\mathbf s-\boldsymbol\mu_{s,k})\big]\quad\text{(Gaussian mixture regression)}`} />
        <Tex tex={S`f(x,y)=\sum_{ij}w_{ij}e^{-\frac{(x-c_j)^2}{2\sigma_x^2}-\frac{(y-c_i)^2}{2\sigma_y^2}},\quad W=\arg\min\|B_yWB_x^\top-F\|^2+\lambda\|W\|^2`} />
        <p>
          GMM regression fits a joint mixture over (x, y, colour) by EM (seeded) and reconstructs E[colour | x, y]. Gaussian RBFs on a lattice and tensor-product Legendre polynomials are fitted by separable (ridge) least
          squares through the SVDs of the 1-D design matrices. The quadtree model splits blocks until a constant/planar/quadratic patch meets an RMS tolerance. Spatial interpolation stores scattered samples (grid, random
          or gradient-adaptive placement) and reconstructs by Delaunay-linear, Clough–Tocher cubic, nearest or thin-plate RBF interpolation.
        </p>
      </>
    ),
  },
  {
    id: "curves",
    title: "Geometric curves",
    body: (
      <>
        <Tex tex={S`\mathbf B(t)=(1-t)^3\mathbf P_0+3(1-t)^2t\mathbf P_1+3(1-t)t^2\mathbf P_2+t^3\mathbf P_3`} />
        <p>
          Region mode: seeded k-means palette → median-filtered label map → OpenCV border following (outer contours and holes) → Gaussian contour smoothing → fit. Edge mode: Canny (scikit-image, quantile hysteresis) →
          8-connected chain tracing → fit. Curve models: Schneider least-squares piecewise cubic Bézier with Newton–Raphson reparameterisation (max error = tolerance), cubic interpolating splines (periodic when closed)
          through Ramer–Douglas–Peucker vertices refined by inserting the worst-fitting contour point until every point is within tolerance, Chebyshev polynomials x(t), y(t), or RDP polylines. Traced boundaries pass
          through the centres of boundary pixels, so each contour is offset by half a pixel (mitred, square caps at reversals) to the pixel-edge outline before fitting. Reconstruction fills regions in painter&apos;s
          order with exact area coverage: even–odd scanline filling on a supersampled grid, box-averaged — piecewise-constant images with axis-aligned regions are reproduced exactly by polylines.
        </p>
      </>
    ),
  },
  {
    id: "sparse",
    title: "Research preview: sparse representation and compressive sensing",
    body: (
      <>
        <Tex
          tex={S`\mathbf y=\Phi\mathbf x,\quad \hat{\boldsymbol\alpha}=\arg\min\tfrac12\|\Phi\Psi\boldsymbol\alpha-\mathbf y\|_2^2+\lambda\|\boldsymbol\alpha\|_1\ \ \text{or}\ \ \min\|\boldsymbol\alpha\|_1\ \text{s.t.}\ \Phi\Psi\boldsymbol\alpha=\mathbf y`}
        />
        <p>
          Block CS stores m Gaussian measurements per block and the seed of Φ; the decoder regenerates Φ and solves the recovery (FISTA, OMP, or LP basis pursuit with HiGHS for 8×8 blocks). Sparse coding uses OMP or L1
          (FISTA) over an overcomplete separable DCT dictionary that the decoder regenerates. Dense float measurements are expensive in bytes; these modules investigate recoverability, not competitive compression.
        </p>
        <p>
          <b>Why &quot;research preview&quot;:</b> both decode correctly, but at the same archive size a plain 8×8 block DCT is clearly better. Measured on the 256 px astronaut (RGB, default parameters); the DCT
          reference is a measured sweep interpolated in log(bytes):
        </p>
        <div className="overflow-x-auto">
          <table className="sci">
            <thead>
              <tr>
                <th style={{ textAlign: "left" }}>method</th>
                <th style={{ textAlign: "left" }}>setting</th>
                <th>archive bytes</th>
                <th>PSNR (dB)</th>
                <th>DCT PSNR, same bytes</th>
                <th>difference</th>
                <th>decode (s)</th>
              </tr>
            </thead>
            <tbody>
              {PREVIEW_RD.map((r) => (
                <tr key={r[0] + r[1]}>
                  <td
                    style={{
                      textAlign: "left",
                      fontFamily: "var(--font-sans)",
                    }}
                  >
                    {r[0]}
                  </td>
                  <td
                    style={{
                      textAlign: "left",
                      fontFamily: "var(--font-sans)",
                    }}
                  >
                    {r[1]}
                  </td>
                  {r.slice(2).map((v, i) => (
                    <td key={i}>{v}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>The DCT decodes in a median 2.0 ms; the raw 8-bit image is 196,608 bytes. ≥ marks a lower bound: the 50% archive is larger than every measured DCT archive.</p>
        <ul className="ml-4 list-disc space-y-1">
          <li>
            <b>Compressive sensing</b> is a sensing technique, not a compressor. Its advantage is recording fewer measurements without knowing the scene. Here the encoder already has the image, so storing dense,
            incompressible random projections and rediscovering the important coefficients with a solver can only lose. At the default 30% the archive is larger than the raw image, and decoding is roughly 400–500× slower
            than the DCT.
          </li>
          <li>
            <b>Sparse coding</b> with a fixed overcomplete DCT dictionary (121 atoms per 8×8 patch) is barely more expressive than the DCT, pays for larger atom indices and selects atoms greedily (OMP). The gap grows
            from 0.7 to 4.0 dB with sparsity. A learned dictionary (e.g. K-SVD) is what would make it competitive.
          </li>
        </ul>
        <p className="text-ink-3">
          Default parameters, no tuning. Reproduce with <span className="num">python scripts/preview_rd.py</span>; details in <span className="num">docs/VALIDATION.md</span>.
        </p>
      </>
    ),
  },
  {
    id: "hybrid",
    title: "Hybrid models and optimisation",
    body: (
      <>
        <Tex tex={S`f=f_{\text{base}}+f_{\text{residual}},\qquad r=I-\mathcal D(\theta_{\text{base}}),\quad \theta_{\text{residual}}=\mathcal E(r)`} />
        <p>
          A hybrid encodes any base model, decodes it, and models the residual with a linear transform (Fourier, wavelet, DCT, SVD, PCA or sparse coding). Both children are stored in one archive and decoded
          independently.
        </p>
        <p>
          Optimisation always runs the full encode → serialise → decode-from-bytes → measure cycle. Rate–distortion sweeps evaluate each method over its budget grid and mark the Pareto front (lower bytes, higher quality)
          and its knee. Target search bisects the budget parameter (≤ 14 evaluations) for the smallest model meeting a quality target, or the best quality within a byte budget; every evaluation is returned. Allocation
          studies compare one global top-k across channels (MSE-optimal under Parseval) with an equal per-channel budget.
        </p>
      </>
    ),
  },
  {
    id: "formula",
    title: "Image ⇄ equation: the formula language",
    body: (
      <>
        <p>
          Fourier, Legendre-polynomial and Gaussian-RBF models can be written out in full as plain text f(x, y): one term per stored coefficient (float32 values to 9 significant digits, float64 to 17, which round-trips
          them exactly). Equation → Image evaluates such text — or any formula typed by hand — over the pixel grid with NumPy. The evaluator parses a safe subset of Python expression syntax (arithmetic, comparisons,
          whitelisted functions, numeric constants); attribute access, names outside the language, strings, calls by keyword and every other construct are rejected.
        </p>
        <Tex tex={S`f_c(i,j)=\sum_{(u,v)\in\mathcal K_c}\frac{m_{uv}|F_c(u,v)|}{\sqrt{HW}}\cos\!\Big(2\pi\big(\tfrac{uj}{H}+\tfrac{vi}{W}\big)+\phi_c(u,v)\Big)`} />
        <p>
          The formula and the archive describe the same function: the tests require them to agree to 10⁻⁶ (float32) or 10⁻¹² (float64), and the rendered 8-bit images are identical. Other methods (wavelets, block DCT,
          SVD, curves …) have no compact closed form in x and y; their complete equation is the .json / .npz equation file, which Equation → Image also accepts. Text formulas are capped at 20,000 terms.
        </p>
      </>
    ),
  },
  {
    id: "metrics",
    title: "Metrics and rate",
    body: (
      <>
        <Tex
          tex={S`\mathrm{MSE}=\tfrac{1}{N}\|I-\hat I\|_2^2,\ \ \mathrm{PSNR}=10\log_{10}\tfrac{1}{\mathrm{MSE}},\ \ \mathrm{MAE}=\tfrac1N\|I-\hat I\|_1,\ \ \mathrm{CR}=\frac{HWC}{|\text{archive}|},\ \ \mathrm{bpp}=\frac{8|\text{archive}|}{HW}`}
        />
        <p>
          Both images are rounded to 8 bits before scoring. SSIM follows Wang et al. (2004): 11×11 Gaussian window σ = 1.5, K₁ = 0.01, K₂ = 0.03, averaged over channels. PSNR of a perfect reconstruction is reported as ∞,
          never as a large finite number. &quot;Retained coefficients&quot; counts every stored scalar (complex values count twice; occupancy bitmaps are side information and are included in the bytes, not the count).
        </p>
      </>
    ),
  },
  {
    id: "limits",
    title: "Limitations, assumptions and parameter sensitivity",
    body: (
      <ul className="ml-4 list-disc space-y-1">
        <li>Archives use generic DEFLATE (zip) entropy coding, not arithmetic coding; absolute rates of all methods are higher than a tuned codec, but comparable with each other.</li>
        <li>Ideal (brick-wall) Fourier masks ring (Gibbs phenomenon); periodic Fourier/DWT boundaries assume the image tiles, producing edge artefacts on non-periodic content.</li>
        <li>Top-k selection is MSE-optimal only for orthonormal bases (Fourier, orthogonal DWT, DCT). For biorthogonal wavelets and over-complete dictionaries it is a heuristic.</li>
        <li>SVD, PCA and patch dictionaries must store their bases; for natural images their rate-distortion is usually inferior to fixed bases at the same bytes.</li>
        <li>GMM regression depends on EM initialisation (seeded k-means), component count and colour scale; high component counts are slow (O(N·K) per iteration).</li>
        <li>High-degree Legendre fits oscillate near the boundary (Runge); RBF conditioning worsens with width — ridge λ trades bias for stability.</li>
        <li>Curve models are sensitive to palette size, label smoothing and tolerance; tiny regions are discarded (min_area) and filled by background colour.</li>
        <li>Memory figures trace NumPy allocations only; OpenCV, BLAS and scikit-learn native buffers are not included. Timings include process scheduling noise.</li>
        <li>Basis pursuit by LP is limited to 8×8 blocks and 6000 blocks; thin-plate interpolation is restricted to 32-neighbour local RBFs.</li>
        <li>Bézier region defaults (label smoothing 3, contour smoothing 1) erase 1–2 px structures; on fine textures the curve archive can exceed the lossless pixel baseline in bytes.</li>
        <li>Interpolating splines bound their deviation at the contour points only; around sharp corners they need many knots, so polylines are cheaper for polygonal shapes.</li>
      </ul>
    ),
  },
];

export default function Docs() {
  return (
    <div>
      <PageHeader index="7" title="Documentation">
        Mathematical methodology, measurement definitions and known limitations. The repository contains the same material in <span className="num">docs/METHODOLOGY.md</span>, <span className="num">docs/API.md</span> and{" "}
        <span className="num">docs/VALIDATION.md</span>; the live OpenAPI schema is served by the backend at <span className="num">/docs</span>.
      </PageHeader>
      <div className="grid grid-cols-1 gap-4 p-3 sm:p-6 xl:grid-cols-[200px_1fr]">
        <nav className="sticky top-4 hidden self-start xl:block">
          {SECTIONS.map((s) => (
            <a key={s.id} href={`#${s.id}`} className="block border-l border-rule py-1 pl-3 text-[12px] text-ink-2 hover:border-accent hover:text-ink">
              {s.title}
            </a>
          ))}
        </nav>
        <div className="min-w-0 max-w-[980px] space-y-4">
          {SECTIONS.map((s) => (
            <section id={s.id} key={s.id}>
              <Panel title={s.title}>
                <div className="space-y-2 text-[12.5px] leading-relaxed text-ink-2">{s.body}</div>
              </Panel>
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}
