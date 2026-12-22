"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { EquationBlock, type Eq } from "@/components/equation";
import { ImagePlot } from "@/components/figures";
import ParamForm from "@/components/ParamForm";
import { Button, ErrorNote, Field, KV, PageHeader, Panel, RepBadge, Select, useAsync } from "@/components/ui";
import { get, imageUrl, post, postForm, reconUrl, type ImageMeta, type ModelSummary, type Recon } from "@/lib/api";
import { bytes, fmt, psnr } from "@/lib/format";
import { useLab } from "@/lib/state";

type Level = "compact" | "balanced" | "high" | "exact";
const LEVELS: { key: Level; label: string }[] = [
  { key: "compact", label: "compact" },
  { key: "balanced", label: "balanced" },
  { key: "high", label: "high fidelity" },
  { key: "exact", label: "maximum" },
];

// Plain-language bases; `formula` = the model can also be written out as plain text f(x, y).
const BASES: { method: string; title: string; formula: boolean; presets: Record<Level, Record<string, unknown>>; note: Record<Level, string> }[] = [
  {
    method: "fourier",
    title: "Fourier series — sum of 2-D cosine waves",
    formula: true,
    presets: { compact: { keep: 0.01 }, balanced: { keep: 0.05 }, high: { keep: 0.2 }, exact: { keep: 1, precision: "float64" } },
    note: { compact: "1% of frequencies", balanced: "5% of frequencies", high: "20% of frequencies", exact: "every frequency, float64: reproduces the image exactly" },
  },
  {
    method: "polynomial",
    title: "Polynomial surface — Legendre polynomials P_a(t) P_b(s)",
    formula: true,
    presets: { compact: { degree_x: 4, degree_y: 4 }, balanced: { degree_x: 12, degree_y: 12 }, high: { degree_x: 32, degree_y: 32 }, exact: { degree_x: 64, degree_y: 64, precision: "float64" } },
    note: { compact: "degree 4", balanced: "degree 12", high: "degree 32", exact: "degree 64" },
  },
  {
    method: "rbf",
    title: "Gaussian radial basis functions — a lattice of Gaussian bumps",
    formula: true,
    presets: { compact: { centres_x: 8 }, balanced: { centres_x: 16 }, high: { centres_x: 32 }, exact: { centres_x: 64, precision: "float64" } },
    note: { compact: "8×8 centres", balanced: "16×16 centres", high: "32×32 centres", exact: "64×64 centres" },
  },
  {
    method: "wavelet",
    title: "Wavelet expansion — Daubechies db4, multi-resolution",
    formula: false,
    presets: { compact: { keep: 0.01 }, balanced: { keep: 0.05 }, high: { keep: 0.2 }, exact: { keep: 1, precision: "float64" } },
    note: { compact: "1% of coefficients", balanced: "5%", high: "20%", exact: "all coefficients, float64: exact" },
  },
  {
    method: "dct",
    title: "Block cosine transform — 8×8 DCT (as in JPEG)",
    formula: false,
    presets: { compact: { keep: 0.01 }, balanced: { keep: 0.05 }, high: { keep: 0.2 }, exact: { keep: 1, precision: "float64" } },
    note: { compact: "1% of coefficients", balanced: "5%", high: "20%", exact: "all coefficients, float64: exact" },
  },
  {
    method: "svd",
    title: "Low-rank matrix — singular value decomposition",
    formula: false,
    presets: { compact: { rank: 4 }, balanced: { rank: 16 }, high: { rank: 48 }, exact: { rank: 1024, precision: "float64" } },
    note: { compact: "rank 4", balanced: "rank 16", high: "rank 48", exact: "full rank, float64: exact" },
  },
  {
    method: "curves",
    title: "Vector curves — Bézier region boundaries",
    formula: false,
    presets: {
      compact: { tolerance: 3, colours: 8 },
      balanced: { tolerance: 1.5, colours: 12 },
      high: { tolerance: 0.75, colours: 16 },
      exact: { curve_model: "polyline", tolerance: 0.3, colours: 24, contour_smoothing: 0, label_smoothing: 0, min_area: 0 },
    },
    note: { compact: "8 colours, 3 px tolerance", balanced: "12 colours, 1.5 px", high: "16 colours, 0.75 px", exact: "24 colours, pixel-edge polygons" },
  },
];

type Result = { image: ImageMeta; model: ModelSummary; eq: Eq | null; recon: Recon | null; formula: string | null; formulaError: string | null };

const FORMULA_PREVIEW = 12000;

export default function ImageToEquation() {
  const { image: working, setImage, setModelId, methods, bump } = useLab();
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [source, setSource] = useState<"upload" | "working" | "sample">("upload");
  const [sample, setSample] = useState("astronaut");
  const [samples, setSamples] = useState<string[]>([]);
  const [size, setSize] = useState(128);
  const [colour, setColour] = useState<"rgb" | "gray">("rgb");
  const [method, setMethod] = useState("fourier");
  const [level, setLevel] = useState<Level>("balanced");
  const [advanced, setAdvanced] = useState(false);
  const [params, setParams] = useState<Record<string, unknown>>({ ...BASES[0].presets.balanced });
  const [res, setRes] = useState<Result | null>(null);
  const [copied, setCopied] = useState(false);
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const { busy, error, run } = useAsync();
  const [stage, setStage] = useState("");

  const base = BASES.find((b) => b.method === method)!;
  const spec = methods.find((m) => m.name === method);

  useEffect(() => {
    get<{ samples: { name: string }[] }>("/samples").then((r) => setSamples(r.samples.map((s) => s.name))).catch(() => {});
  }, []);
  // method, level and parameters change together, in the same event: a separate effect
  // could let a quick "Generate" send the previous method's parameters
  const choose = (m: string, l: Level) => {
    setMethod(m);
    setLevel(l);
    setParams({ ...BASES.find((b) => b.method === m)!.presets[l] });
  };
  useEffect(() => {
    if (working && !file) setSource("working");
  }, [working]); // eslint-disable-line react-hooks/exhaustive-deps

  const pick = (f: File | undefined | null) => {
    if (!f) return;
    setFile(f);
    setSource("upload");
  };

  const generate = () =>
    run(async () => {
      setRes(null);
      setStage("normalising image");
      let image: ImageMeta;
      if (source === "upload") {
        if (!file) throw new Error("choose an image file first");
        const fd = new FormData();
        fd.append("file", file);
        fd.append("max_dim", String(size));
        fd.append("align", "8");
        fd.append("force_gray", String(colour === "gray"));
        image = await postForm<ImageMeta>("/images", fd);
      } else if (source === "sample") {
        image = await post<ImageMeta>(`/samples/${sample}/load`, { max_dim: size, align: 8, force_gray: colour === "gray" });
      } else {
        if (!working) throw new Error("no working image — upload one");
        image = working;
      }
      setImage(image);
      setStage("extracting the equation");
      const model = await post<ModelSummary>("/models", { image_id: image.id, method, params, colour_space: colour, seed: 0 });
      setModelId(model.id);
      bump();
      setStage("rendering the equation and reconstructing from it");
      const [eq, recon, ftext] = await Promise.all([
        get<Eq>(`/models/${model.id}/equation?n_terms=8&channel=0`).catch(() => null),
        post<Recon>("/reconstructions", { model_id: model.id }).catch(() => null),
        base.formula
          ? fetch(`/api/models/${model.id}/export?format=formula`).then(async (r) => (r.ok ? { text: await r.text(), err: null } : { text: null, err: (await r.json().catch(() => ({ detail: r.statusText }))).detail as string }))
          : Promise.resolve({ text: null, err: null }),
      ]);
      setRes({ image, model, eq, recon, formula: ftext.text, formulaError: ftext.err });
      setStage("");
    });

  const openInRenderer = () => {
    if (!res?.formula) return;
    sessionStorage.setItem("e2i.formula", res.formula);
    sessionStorage.setItem("e2i.formula.reference", res.image.id);
    router.push("/equation-to-image?from=image");
  };

  const download = (text: string, name: string) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const [h, w] = res ? res.model.shape : [0, 0];
  return (
    <div>
      <PageHeader index="→" title="Image → Equation">
        Upload an image and receive its mathematical equation: the closed form, the coefficients, and — for Fourier, polynomial and Gaussian-RBF models — the complete equation as plain text f(x, y)
        that regenerates the image in <Link href="/equation-to-image" className="text-accent underline-offset-2 hover:underline">Equation → Image</Link>. Every number shown is computed from the stored equation; the original is used
        only to score the result.
      </PageHeader>
      <div className="space-y-4 p-3 sm:p-6">
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          <Panel title="1 · Image">
            <div className="mb-3 flex gap-1">
              {(["upload", "sample", "working"] as const).map((k) => (
                <Button key={k} kind={source === k ? "primary" : "default"} onClick={() => setSource(k)} disabled={k === "working" && !working}>
                  {k === "upload" ? "upload a file" : k === "sample" ? "sample image" : "working image"}
                </Button>
              ))}
            </div>
            {source === "upload" && (
              <div
                onClick={() => input.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDrag(true);
                }}
                onDragLeave={() => setDrag(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDrag(false);
                  pick(e.dataTransfer.files?.[0]);
                }}
                className={`cursor-pointer border border-dashed px-4 py-7 text-center text-[12px] ${drag ? "border-accent bg-accent-soft" : "border-rule text-ink-3 hover:bg-sunk"}`}
              >
                {file ? (
                  <span className="num text-ink">
                    {file.name} · {bytes(file.size)}
                  </span>
                ) : (
                  <>
                    drop an image here or click to choose
                    <div className="num mt-1 text-[10.5px]">PNG JPEG TIFF BMP WEBP GIF PPM · ≤ 25 MiB</div>
                  </>
                )}
                <input ref={input} type="file" accept="image/*" className="hidden" onChange={(e) => pick(e.target.files?.[0])} />
              </div>
            )}
            {source === "sample" && (
              <Field label="sample">
                <Select value={sample} options={samples.length ? samples : [sample]} onChange={setSample} />
              </Field>
            )}
            {source === "working" && working && (
              <div className="flex items-center gap-3 text-[12px]">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={imageUrl(working.id)} alt="" className="h-16 w-16 border border-rule object-cover" />
                <div className="num text-ink-2">
                  {working.name} · {working.shape[1]}×{working.shape[0]}×{working.shape[2]}
                  <div className="text-ink-3">used at its current working size</div>
                </div>
              </div>
            )}
            <div className="mt-3 grid grid-cols-2 gap-3">
              {source !== "working" ? (
                <Field label="working size (longest side)" hint="Larger images need more terms for the same fidelity.">
                  <Select value={size} options={[64, 128, 256, 512]} labels={{ 64: "64 px", 128: "128 px", 256: "256 px", 512: "512 px" }} onChange={setSize} />
                </Field>
              ) : (
                <div />
              )}
              <Field label="colour">
                <Select value={colour} options={["rgb", "gray"] as ("rgb" | "gray")[]} labels={{ rgb: "colour (R, G, B)", gray: "grayscale (luminance)" }} onChange={setColour} />
              </Field>
            </div>
          </Panel>
          <Panel title="2 · Kind of equation">
            <div className="space-y-1">
              {BASES.map((b) => (
                <label key={b.method} className={`flex cursor-pointer items-center gap-2 border px-2.5 py-1.5 text-[12.5px] ${b.method === method ? "border-accent bg-accent-soft/60" : "border-rule hover:bg-sunk"}`}>
                  <input type="radio" name="basis" checked={b.method === method} onChange={() => choose(b.method, level)} />
                  <span className="flex-1">{b.title}</span>
                  {b.formula ? <span className="num text-[10.5px] text-accent">text formula</span> : <span className="num text-[10.5px] text-ink-3">equation file</span>}
                </label>
              ))}
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-1">
              <span className="label mr-1">detail</span>
              {LEVELS.map((l) => (
                <Button key={l.key} kind={l.key === level ? "primary" : "default"} onClick={() => choose(method, l.key)}>
                  {l.label}
                </Button>
              ))}
              <span className="ml-2 text-[11.5px] text-ink-3">{base.note[level]}</span>
            </div>
            <button className="mt-3 text-[11.5px] text-accent hover:underline" onClick={() => setAdvanced((a) => !a)}>
              {advanced ? "hide" : "show"} all parameters
            </button>
            {advanced && spec && (
              <div className="mt-2 border-t border-rule pt-3">
                <ParamForm spec={spec} value={params} onChange={setParams} />
              </div>
            )}
          </Panel>
        </div>
        <div className="flex items-center gap-3">
          <Button kind="primary" onClick={generate} disabled={busy || (source === "upload" && !file)}>
            Generate equation
          </Button>
          {busy && <span className="num text-[11.5px] text-ink-3">{stage}…</span>}
        </div>
        <ErrorNote error={error} />

        {res && (
          <>
            <Panel
              title="3 · Result"
              right={
                <span className="flex items-center gap-2">
                  <RepBadge rep={res.model.representation} />
                  <span className="num text-[11px] text-ink-3">model {res.model.id}</span>
                </span>
              }
            >
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_1fr_0.9fr]">
                <div>
                  <div className="label mb-1">your image (normalised)</div>
                  <ImagePlot src={imageUrl(res.image.id, colour === "gray" ? "gray" : "rgb")} w={w} h={h} height={250} />
                </div>
                <div>
                  <div className="label mb-1">image drawn from the equation alone</div>
                  {res.recon ? <ImagePlot src={reconUrl(res.recon.id)} w={w} h={h} height={250} /> : <div className="text-[12px] text-ink-3">reconstruction failed</div>}
                </div>
                <KV
                  rows={[
                    ["PSNR", res.recon?.quality ? psnr(res.recon.quality) : "—"],
                    ["SSIM", res.recon?.quality ? fmt(res.recon.quality.ssim, 4) : "—"],
                    ["max |error|", res.recon?.quality ? fmt(res.recon.quality.max_abs_error, 4) : "—"],
                    ["stored numbers", res.model.rate.coefficient_count.toLocaleString()],
                    ["equation file size", bytes(res.model.rate.model_bytes)],
                    ["raw 8-bit image", bytes(res.model.rate.raw_bytes_8bit)],
                    ["compression ratio", `${fmt(res.model.rate.compression_ratio, 3)} : 1`],
                  ]}
                />
              </div>
            </Panel>

            {res.eq && <EquationBlock eq={res.eq} />}

            <Panel title="4 · The complete equation">
              {base.formula ? (
                res.formula ? (
                  <>
                    <div className="mb-2 text-[12px] text-ink-2">
                      Plain-text formula with every stored coefficient ({res.formula.length.toLocaleString()} characters). Rendering it — in this app or with any NumPy-style evaluator — regenerates the image above.
                      Coordinates: <span className="num">i, j</span> = column, row; <span className="num">s, t</span> ∈ (−1, 1).
                    </div>
                    <pre className="num max-h-[320px] overflow-auto whitespace-pre-wrap break-all border border-rule bg-paper p-2.5 text-[10.5px] leading-relaxed text-ink-2">
                      {res.formula.length > FORMULA_PREVIEW ? res.formula.slice(0, FORMULA_PREVIEW) + `\n… ${(res.formula.length - FORMULA_PREVIEW).toLocaleString()} more characters (copy or download for the full text)` : res.formula}
                    </pre>
                    <div className="mt-2 flex flex-wrap gap-2">
                      <Button kind="primary" onClick={openInRenderer}>
                        Render this formula → image
                      </Button>
                      <Button
                        onClick={async () => {
                          await navigator.clipboard.writeText(res.formula!);
                          setCopied(true);
                          setTimeout(() => setCopied(false), 1500);
                        }}
                      >
                        {copied ? "copied" : "copy formula"}
                      </Button>
                      <Button onClick={() => download(res.formula!, `e2i_${res.model.method}_${res.model.id}.formula.txt`)}>download formula (.txt)</Button>
                    </div>
                  </>
                ) : (
                  <div className="text-[12px] text-ink-2">
                    No text formula: {res.formulaError ?? "unavailable"}. Choose a lower detail level or a smaller working size, or use the equation file below — it is equally complete.
                  </div>
                )
              ) : (
                <div className="text-[12px] text-ink-2">
                  {base.title.split(" — ")[0]} has no compact closed form in x and y; its complete equation is the equation file below (basis description + every coefficient), which
                  Equation → Image turns back into the image.
                </div>
              )}
              <div className="mt-4 border-t border-rule pt-3">
                <div className="label mb-1.5">equation files (complete and reproducible)</div>
                <div className="flex flex-wrap gap-2">
                  {[
                    ["json", "equation (.json)"],
                    ["npz", "NumPy archive (.npz)"],
                    ["tex", "LaTeX document (.tex)"],
                    ["csv", "coefficient table (.csv)"],
                  ].map(([f, label]) => (
                    <a key={f} href={`/api/models/${res.model.id}/export?format=${f}`} download>
                      <Button>{label}</Button>
                    </a>
                  ))}
                  <Link href="/equation-to-image">
                    <Button>upload an equation file → image</Button>
                  </Link>
                  <Link href="/equations">
                    <Button>full Equation Explorer</Button>
                  </Link>
                </div>
              </div>
            </Panel>
          </>
        )}
        {!res && !busy && (
          <div className="text-[12px] text-ink-3">
            Tip: “maximum” detail with Fourier, wavelet, DCT or SVD stores every coefficient in float64 and reproduces the image exactly (verified on encode). Lower levels keep only the strongest terms; the
            scores show exactly what is lost.
          </div>
        )}
      </div>
    </div>
  );
}
