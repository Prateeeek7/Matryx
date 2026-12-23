# Equation2Image

A computational framework for representing images as mathematical models, analysing those models, and reconstructing images **from the stored model alone**.

**Live site:** [matryx-seven.vercel.app](https://matryx-seven.vercel.app)

> The frontend runs on Vercel and the Python backend on Render's free tier ([matryx-api.onrender.com](https://matryx-api.onrender.com/docs), built from `backend/Dockerfile` by [`render.yaml`](render.yaml)). The free backend sleeps after 15 minutes without visitors, so the first request afterwards takes about a minute. It has 0.1 CPU, so an equation takes tens of seconds and a full method comparison a few minutes; run it locally for full speed (see [Run](#run)). Uploaded data is kept only until the backend restarts, and each browser sees only the images and models it created.

- **Image → Equation**: upload a picture and get its equation: the closed form in LaTeX, every coefficient, and, for Fourier, Legendre-polynomial and Gaussian-RBF models, a plain-text formula f(x, y).
- **Equation → Image**: type or upload a formula, or upload an equation file (`.json` / `.npz`) of any method, and get the image back.
- **Laboratory**: 15 representation methods with numerical extraction, an equation explorer, independent reconstruction, equal-budget comparison, rate–distortion optimisation and controlled experiments.

Every number shown in the interface comes from a real encode → serialise → decode → measure cycle. Nothing is mocked, and every value has a test behind it (see [docs/VALIDATION.md](docs/VALIDATION.md)).

```
backend/    FastAPI + NumPy/SciPy/OpenCV/PyWavelets/scikit-image/scikit-learn
  e2i/        the library: transforms, model format, reconstruction, metrics, optimisation, formula language
  api/        HTTP layer, worker pool, storage
  tests/      253 tests
  configs/    saved experiment configurations
  samples/    deterministic sample dataset (10 images, 6 categories)
  scripts/    benchmark.py: regenerates docs/results; preview_rd.py: research-preview vs DCT at equal size
frontend/   Next.js 15, React 19, TypeScript, Tailwind v4, Plotly, KaTeX
docs/       METHODOLOGY.md, API.md, VALIDATION.md, results/
```

## Setup

You need Python ≥ 3.11 (developed on 3.13) and Node ≥ 20.

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python samples/generate_samples.py      # only if samples/images is missing
```

```bash
cd frontend
npm install
```

## Run

Start the backend first. It listens on port 8765:

```bash
cd backend && .venv/bin/uvicorn api.main:app --port 8765
```

Then start the frontend at http://localhost:3000. It proxies `/api/*` to the backend:

```bash
cd frontend && npm run dev
```

The interactive OpenAPI schema is at http://localhost:8765/docs.

| variable | default | meaning |
|---|---|---|
| `E2I_DATA_DIR` | `backend/data` | images, models, reconstructions, experiments, transform cache |
| `E2I_WORKERS` | `min(4, cores − 1)` | worker processes for encoding, decoding and experiments |
| `E2I_TASK_TIMEOUT` | `180` | seconds before a task is cancelled (HTTP 504) |
| `E2I_WORKER_MEMORY_MB` | unset | address-space limit per worker (`RLIMIT_AS`) where the OS supports it |
| `E2I_SCOPE_BY_CLIENT` | unset | `1` on public deployments: lists and deletes cover only what the requesting browser created (anonymous `e2i_client` cookie) |
| `E2I_API_URL` | `http://127.0.0.1:8765` | backend URL that the frontend proxies to |

## Using it

1. **Image → Equation**:
   - Choose an image (upload, sample, or the current working image).
   - Choose a kind of equation and a detail level, then click *Generate equation*.
   - You see the original next to the image drawn from the equation, with PSNR/SSIM, size and compression ratio, the LaTeX equation, the full text formula, and downloads (`.json`, `.npz`, `.tex`, `.csv`, `.formula.txt`).
   - The *maximum* level with Fourier, wavelet, DCT or SVD stores every coefficient in float64 and reproduces the image exactly. Encoding verifies this.
2. **Equation → Image**:
   - The *formula* tab evaluates f(x, y) over the pixel grid. The language reference sits next to the editor.
   - The *equation file* tab accepts `.json` / `.npz` exports of any method.
3. **Laboratory (§1–§7)**: workspace, extraction, equation explorer, reconstruction lab, comparative analysis, experiments and documentation.

### Offline

Both commands use the stored equation only; no server or original image is involved:

```bash
cd backend && .venv/bin/python -m e2i.reconstruct.engine model.e2i.npz out.png     # any method
```

```bash
cd backend && .venv/bin/python -m e2i.formula model.formula.txt out.png            # text formula
```

For the same model, the two commands produce identical 8-bit images.

## Tests and benchmarks

```bash
cd backend && .venv/bin/python -m pytest -q
```

```bash
cd backend && .venv/bin/python scripts/benchmark.py --config configs/compare_all_5pct.json --size 256 --out ../docs/results
```

```bash
cd frontend && npx tsc --noEmit
```

The benchmark writes `docs/results/<config>_<size>px.{csv,md}` with PSNR, SSIM and archive bytes for every sample, plus the software environment. The committed tables were produced this way.

## Documentation

- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): the mathematics of each method, the model format, reconstruction independence, metrics, optimisation, and the formula language.
- [docs/API.md](docs/API.md): every HTTP endpoint.
- [docs/VALIDATION.md](docs/VALIDATION.md): what the tests verify, benchmark results, limitations and parameter sensitivity.
