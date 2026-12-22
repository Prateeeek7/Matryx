# HTTP API

The backend is FastAPI on `http://127.0.0.1:8765` (`uvicorn api.main:app --port 8765`). The frontend proxies `/api/*` to it. The live OpenAPI schema and request validator are at `/docs`.

**Conventions**

- **Errors:**

  | status | meaning |
  |---|---|
  | 404 | the id does not exist |
  | 422 | invalid input, with a readable `detail` |
  | 504 | a task exceeded `E2I_TASK_TIMEOUT` |

- **Heavy work runs in a process pool.** Encoding, decoding, rendering and experiments all run there. Single operations return when done; experiments return a job.
- **Ids.** Images, models and reconstructions have 12-hex-digit ids.
- **Images.** PNG responses are 8-bit. In JSON, images travel as `data:image/png;base64,…` URIs, and numeric arrays as `{shape, dtype, data: base64}` (float32).

## Service

| method | path | description |
|---|---|---|
| GET | `/api/health` | status, version, worker count, data directory |
| GET | `/api/methods` | method catalogue: name, title, family, status (`implemented` / `research_preview`), nominal representation, parameter schema, budget parameter and grid |
| GET | `/api/configs` | saved experiment configurations from `backend/configs/*.json` |

## Images

| method | path | description |
|---|---|---|
| GET | `/api/samples` | sample dataset manifest (10 images, 6 categories) |
| POST | `/api/samples/{name}/load` | body `{max_dim=256, align=8, force_gray=false}` → image metadata |
| POST | `/api/images` | multipart: `file`, `max_dim` (16–1024), `align` (1,2,4,8,16,32), `force_gray` → image metadata (normalisation steps, source format and size, digest). Formats: PNG, JPEG, TIFF, BMP, WEBP, GIF, PPM; ≤ 25 MiB |
| GET | `/api/images` | list |
| GET | `/api/images/{iid}` | metadata |
| DELETE | `/api/images/{iid}` | delete |
| GET | `/api/images/{iid}/png?colour_space=rgb\|gray\|ycbcr` | the normalised image (`gray` shows the luma reference) |
| GET | `/api/images/{iid}/analysis/spectrum?channel&colour_space&max_side` | log-magnitude and phase of the centred DFT, radial power profile |
| GET | `/api/images/{iid}/analysis/decomposition?cutoff&colour_space` | ideal low/high-pass split and its reconstruction error |
| GET | `/api/images/{iid}/analysis/wavelet?wavelet&level&channel&colour_space` | sub-band mosaic and band energies |
| GET | `/api/images/{iid}/analysis/svd?colour_space` | singular values and cumulative energy per channel |
| GET | `/api/images/{iid}/analysis/distribution?colour_space&components&seed` | histograms and a seeded colour-space GMM |
| GET | `/api/images/{iid}/analysis/edges?sigma&low&high` | Canny edge map (quantile hysteresis) |

## Models (equations)

| method | path | description |
|---|---|---|
| POST | `/api/models` | body `{image_id, method, params={}, colour_space="rgb", seed=0}` → model summary (rate, coefficient count, verified representation, timing, parameters, method-specific diagnostics) |
| POST | `/api/models/import` | multipart `file`: a `.npz` archive or `.json` export → model summary (`imported: true`, not linked to any image) |
| GET | `/api/models?image_id=` | list, optionally for one image |
| GET | `/api/models/{mid}` | summary |
| DELETE | `/api/models/{mid}` | delete |
| GET | `/api/models/{mid}/equation?n_terms=8&channel=0` | LaTeX: general form, definitions, colour transform, instantiated equation with the n strongest terms, symbol table (hybrids include their children) |
| GET | `/api/models/{mid}/coefficients?offset&limit&sort=magnitude\|index&array=` | paged coefficient table |
| GET | `/api/models/{mid}/export?format=npz\|json\|tex\|csv\|formula` | download. `formula` is plain text f(x, y) for Fourier, polynomial and RBF models (≤ 20,000 terms); 422 for other methods |
| GET | `/api/models/{mid}/curves?limit&max_points` | sampled curve geometry (curves models) |
| GET | `/api/models/{mid}/fourier/terms?n&channel` | strongest Fourier terms with frequency, amplitude and phase |
| GET | `/api/models/{mid}/fourier/term/{term}` | one basis image |

## Formulas (equation text → image)

| method | path | description |
|---|---|---|
| GET | `/api/formula/language` | variables, functions, output channels, operators, examples |
| POST | `/api/formula/render` | renders a formula (see below) |

`POST /api/formula/render` request body:

```json
{
  "formula": "# @size 256x256\nf = 0.5 + 0.5*cos(40*pi*r)",
  "width": null, "height": null,
  "range": "clip",
  "save": false,
  "name": "formula",
  "reference_image_id": null
}
```

**Request fields**

- **width, height:** 1–1024 px. If omitted, the size comes from `# @size`, else 256×256.
- **range:** `clip` or `minmax`.
- **save:** `true` stores the result as a lab image (it must be at least 8×8).
- **reference_image_id:** optional. If set, the result is scored against that image, which must have the same size.

**Response**

- `png`: the image.
- `channels` and `colour_space`.
- `size`: `[W, H]`.
- `stats`: `min` and `max` of the raw values, `out_of_range_fraction`, `non_finite_fraction`, and `mapping`.
- `comparison` (optional): PSNR, SSIM, MSE, MAE and max |error|.
- `image` (optional): the saved image's metadata.

An invalid formula returns 422 with the line number and reason. See [METHODOLOGY.md §10](METHODOLOGY.md#10-image--equation-the-formula-language) for the language.

## Reconstruction

| method | path | description |
|---|---|---|
| POST | `/api/reconstructions` | body `{model_id, options={}, evaluate=true}` → `{id, decode: {decode_seconds, fraction_out_of_range_before_clip, …}, quality?, rate, inputs, …}` |
| GET | `/api/reconstructions/{rid}` | metadata |
| GET | `/api/reconstructions/{rid}/png` | the reconstructed image |
| GET | `/api/reconstructions/{rid}/error?kind=abs\|signed` | error map (channel mean) |
| GET | `/api/reconstructions/{rid}/spectrum?channel&max_side` | spectrum of the reconstruction |

**Notes**

- **The decoder gets only the archive.** `inputs` lists what it read, which is always just the model archive.
- **Scoring.** The original image is loaded *after* decoding, only to compute `quality`. Imported models are not scored.
- **Partial reconstruction.** `options` may contain `top_n`, `levels`, `rank`, `components` or `degree`, to decode with fewer terms than are stored.

## Experiments (asynchronous jobs)

Every experiment endpoint returns a job, `{id, kind, status: queued|running|done|error|cancelled, progress, message, result?}`.

| method | path | description |
|---|---|---|
| POST | `/api/experiments/compare` | body `{image_id, colour_space, seed, configs: [{method, params, colour_space?, label?}], save_artifacts=true}`, 1–32 configs → records with rate, quality, timing and memory; Pareto flags |
| POST | `/api/experiments/rate-distortion` | body `{image_id, colour_space, seed, configs: [{method, params, budgets?}], points?}` → one record per (method, budget), Pareto front and knee |
| POST | `/api/experiments/search` | body `{image_id, method, params, target_metric, target_value, colour_space, seed, max_evals=14}`; `target_metric` ∈ psnr, ssim, mse, rmse, mae, model_bytes, bits_per_pixel, compression_ratio → best model and the full trace |
| POST | `/api/experiments/allocation` | body `{image_id, method: fourier\|wavelet\|dct, params, colour_space="ycbcr", seed}` → global vs per-channel allocation records |
| GET | `/api/jobs` | list (without results) |
| GET | `/api/jobs/{jid}` | status and result (finished jobs are also read from the experiment store) |
| DELETE | `/api/jobs/{jid}` | cancel |
| GET | `/api/experiments` | experiment history |
| GET | `/api/experiments/{eid}/export?format=csv\|json` | download records |

## Example: image → equation → image with curl

1. Upload an image:

   ```bash
   curl -s -F file=@photo.jpg -F max_dim=128 localhost:8765/api/images
   ```

2. Fit a Fourier model, replacing `<iid>` with the image id from step 1:

   ```bash
   curl -s -X POST localhost:8765/api/models -H 'content-type: application/json' -d '{"image_id":"<iid>","method":"fourier","params":{"keep":0.1}}'
   ```

3. Download the formula, replacing `<mid>` with the model id from step 2:

   ```bash
   curl -s "localhost:8765/api/models/<mid>/export?format=formula" -o photo.formula.txt
   ```

4. Render the formula without the server:

   ```bash
   cd backend && .venv/bin/python -m e2i.formula ../photo.formula.txt ../photo_from_formula.png
   ```
