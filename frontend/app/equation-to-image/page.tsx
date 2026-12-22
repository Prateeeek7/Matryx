"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { EquationBlock, type Eq } from "@/components/equation";
import { ImagePlot } from "@/components/figures";
import { Button, ErrorNote, Field, inputCls, KV, PageHeader, Panel, RepBadge, Select, Tabs, useAsync } from "@/components/ui";
import { get, imageUrl, post, postForm, reconUrl, type ImageMeta, type ModelSummary, type Quality, type Recon } from "@/lib/api";
import { bytes, fmt, psnr } from "@/lib/format";
import { useLab } from "@/lib/state";

type Language = { variables: Record<string, string>; functions: string[]; outputs: string; operators: string; size_pragma: string; examples: Record<string, string> };
type Rendered = {
  png: string;
  channels: string[];
  colour_space: string;
  size: [number, number];
  stats: { min: number | null; max: number | null; non_finite_fraction: number; out_of_range_fraction: number; mapping: string };
  comparison?: (Quality & { reference_image_id: string }) | { error: string };
  image?: ImageMeta;
};

const MAX_EDITOR_CHARS = 200_000; // longer formulas are kept off-screen (the textarea would be sluggish)

export default function EquationToImage() {
  const [tab, setTab] = useState<"formula" | "file">("formula");
  return (
    <div>
      <PageHeader index="←" title="Equation → Image">
        Give an equation, get the image. Type or upload a formula f(x, y) — including one exported from{" "}
        <Link href="/image-to-equation" className="text-accent underline-offset-2 hover:underline">
          Image → Equation
        </Link>{" "}
        — and it is evaluated pixel by pixel; or upload an equation file (.json / .npz) of any method and it is reconstructed from its coefficients. Nothing but the equation is used.
      </PageHeader>
      <div className="px-3 pt-3 sm:px-6">
        <Tabs
          tabs={[
            { key: "formula", label: "formula f(x, y)" },
            { key: "file", label: "equation file (.json / .npz)" },
          ]}
          value={tab}
          onChange={(k) => setTab(k as "formula" | "file")}
        />
      </div>
      <div className="p-3 pt-4 sm:p-6 sm:pt-4">
        {/* both stay mounted so a loaded formula or file survives switching tabs */}
        <div className={tab === "formula" ? "" : "hidden"}>
          <FormulaTab />
        </div>
        <div className={tab === "file" ? "" : "hidden"}>
          <FileTab />
        </div>
      </div>
    </div>
  );
}

function sizeFromPragma(text: string): [number, number] | null {
  const m = text.match(/^\s*#\s*@size\s+(\d+)\s*[x×]\s*(\d+)/m);
  return m ? [Number(m[1]), Number(m[2])] : null;
}

function downloadDataUri(uri: string, name: string) {
  const a = document.createElement("a");
  a.href = uri;
  a.download = name;
  a.click();
}

function FormulaTab() {
  const { image: working, setImage, bump } = useLab();
  const [lang, setLang] = useState<Language | null>(null);
  const [text, setText] = useState("");
  const [hidden, setHidden] = useState<string | null>(null); // a formula too long to edit comfortably
  const [W, setW] = useState(256);
  const [H, setH] = useState(256);
  const [range, setRange] = useState<"clip" | "minmax">("clip");
  const [refId, setRefId] = useState<string | null>(null);
  const [out, setOut] = useState<Rendered | null>(null);
  const [saved, setSaved] = useState<ImageMeta | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const { busy, error, run } = useAsync();

  const formula = hidden ?? text;
  const load = (t: string, reference: string | null = null) => {
    if (t.length > MAX_EDITOR_CHARS) {
      setHidden(t);
      setText("");
    } else {
      setHidden(null);
      setText(t);
    }
    const sz = sizeFromPragma(t);
    if (sz) {
      setW(sz[0]);
      setH(sz[1]);
    }
    setRefId(reference);
    setOut(null);
    setSaved(null);
  };

  const initialised = useRef(false);
  useEffect(() => {
    get<Language>("/formula/language").then(setLang).catch(() => {});
    if (initialised.current) return; // effects run twice in development (StrictMode)
    initialised.current = true;
    const t = sessionStorage.getItem("e2i.formula");
    if (t) {
      load(t, sessionStorage.getItem("e2i.formula.reference"));
      sessionStorage.removeItem("e2i.formula");
      sessionStorage.removeItem("e2i.formula.reference");
    } else {
      load("# @size 256x256\nf = 0.5 + 0.5*cos(40*pi*r)");
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const render = (save = false) =>
    run(async () => {
      const r = await post<Rendered>("/formula/render", { formula, width: W, height: H, range, reference_image_id: refId, save, name: "formula image" });
      setOut(r);
      if (!save) setSaved(null);
      if (r.image) {
        setSaved(r.image);
        setImage(r.image);
        bump();
      }
    });

  const cmp = out?.comparison;
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1.25fr_1fr]">
        <Panel
          title="Formula"
          right={
            <span className="flex items-center gap-2">
              <Button kind="ghost" onClick={() => fileInput.current?.click()}>
                upload .txt
              </Button>
              <input
                ref={fileInput}
                type="file"
                accept=".txt,.formula,text/plain"
                className="hidden"
                onChange={async (e) => {
                  const f = e.target.files?.[0];
                  if (f) load(await f.text());
                  e.target.value = "";
                }}
              />
            </span>
          }
        >
          {hidden ? (
            <div className="border border-rule bg-paper p-3 text-[12px] text-ink-2">
              <div className="num">loaded formula · {hidden.length.toLocaleString()} characters · {hidden.split("\n").length} lines</div>
              <pre className="num mt-2 max-h-[160px] overflow-auto whitespace-pre-wrap break-all text-[10.5px] text-ink-3">{hidden.slice(0, 1500)}…</pre>
              <div className="mt-2 flex gap-2">
                <Button onClick={() => load("")}>clear</Button>
                <Button
                  onClick={() => {
                    setText(hidden);
                    setHidden(null);
                  }}
                >
                  edit anyway
                </Button>
              </div>
            </div>
          ) : (
            <textarea
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                const sz = sizeFromPragma(e.target.value);
                if (sz) {
                  setW(sz[0]);
                  setH(sz[1]);
                }
              }}
              spellCheck={false}
              placeholder="f = 0.5 + 0.5*sin(2*pi*(4*x + 3*y))"
              className={`${inputCls} num h-[240px] w-full resize-y text-[12px] leading-relaxed`}
            />
          )}
          <div className="mt-2 flex flex-wrap items-center gap-1">
            <span className="label mr-1">examples</span>
            {lang &&
              Object.entries(lang.examples).map(([k, v]) => (
                <Button key={k} kind="ghost" onClick={() => load(v)}>
                  {k}
                </Button>
              ))}
          </div>
          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Field label="width W (px)">
              <input type="number" min={1} max={1024} value={W} onChange={(e) => setW(Math.max(1, Math.min(1024, Number(e.target.value) || 1)))} className={`${inputCls} num`} />
            </Field>
            <Field label="height H (px)">
              <input type="number" min={1} max={1024} value={H} onChange={(e) => setH(Math.max(1, Math.min(1024, Number(e.target.value) || 1)))} className={`${inputCls} num`} />
            </Field>
            <Field label="values outside [0, 1]" hint="clip: values are intensities, clamped to [0, 1]. min-max: the value range is stretched to [0, 1].">
              <Select value={range} options={["clip", "minmax"] as ("clip" | "minmax")[]} labels={{ clip: "clip", minmax: "stretch min–max" }} onChange={setRange} />
            </Field>
            <Field label="compare with" hint="Optional: score the rendered image against an image already in the lab (same size).">
              <Select
                value={refId ?? ""}
                options={["", ...(working ? [working.id] : []), ...(refId && refId !== working?.id ? [refId] : [])]}
                labels={{ "": "nothing", ...(working ? { [working.id]: `working image · ${working.name}` } : {}), ...(refId && refId !== working?.id ? { [refId]: `source image ${refId}` } : {}) }}
                onChange={(v) => setRefId(v || null)}
              />
            </Field>
          </div>
          <div className="mt-3 flex items-center gap-2">
            <Button kind="primary" onClick={() => render(false)} disabled={busy || !formula.trim()}>
              Render image
            </Button>
            {busy && <span className="num text-[11.5px] text-ink-3">evaluating {W}×{H} pixels…</span>}
          </div>
          <div className="mt-2">
            <ErrorNote error={error} />
          </div>
        </Panel>
        <Panel title="Language">
          {lang ? (
            <div className="space-y-2.5 text-[12px]">
              <div>
                <div className="label mb-1">coordinates</div>
                <table className="w-full">
                  <tbody>
                    {Object.entries(lang.variables).map(([k, v]) => (
                      <tr key={k} className="border-b border-rule-2 last:border-0">
                        <td className="num w-[72px] py-0.5 pr-2 text-ink">{k}</td>
                        <td className="py-0.5 text-ink-2">{v}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div>
                <div className="label mb-1">output channels</div>
                <div className="num text-ink-2">{lang.outputs}</div>
              </div>
              <div>
                <div className="label mb-1">operators</div>
                <div className="num text-ink-2">{lang.operators}</div>
              </div>
              <div>
                <div className="label mb-1">functions</div>
                <div className="num leading-relaxed text-ink-2">{lang.functions.join("  ")}</div>
                <div className="mt-1 text-ink-3">
                  <span className="num">P(k, u)</span> Legendre polynomial of degree k; <span className="num">gauss(u)</span> = exp(−u²/2); <span className="num">step(u)</span> = 1 for u ≥ 0.
                </div>
              </div>
              <div className="text-ink-3">
                Several lines of <span className="num">name = expression</span> are allowed; a single bare expression means <span className="num">f = …</span>. A line <span className="num">{lang.size_pragma}</span> sets
                the default size. Values are intensities (0 = black, 1 = white).
              </div>
            </div>
          ) : (
            <div className="text-[12px] text-ink-3">loading…</div>
          )}
        </Panel>
      </div>

      {out && (
        <Panel title="Rendered image" right={<span className="num text-[11px] text-ink-3">{out.channels.join(", ")} · {out.colour_space}</span>}>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_1fr_0.9fr]">
            <div>
              <div className="label mb-1">image of the equation</div>
              <ImagePlot src={out.png} w={out.size[0]} h={out.size[1]} height={300} />
            </div>
            {cmp && "reference_image_id" in cmp ? (
              <div>
                <div className="label mb-1">reference image (for scoring only)</div>
                <ImagePlot src={imageUrl(cmp.reference_image_id, out.colour_space === "gray" ? "gray" : "rgb")} w={out.size[0]} h={out.size[1]} height={300} />
              </div>
            ) : (
              <div />
            )}
            <div className="space-y-3">
              <KV
                rows={[
                  ["size", `${out.size[0]} × ${out.size[1]} px`],
                  ["raw value range", out.stats.min === null ? "no finite values" : `[${fmt(out.stats.min, 5)}, ${fmt(out.stats.max, 5)}]`],
                  ["display mapping", out.stats.mapping],
                  ["outside [0, 1]", `${fmt(100 * out.stats.out_of_range_fraction, 3)} % of samples`],
                  ["non-finite (NaN/∞)", `${fmt(100 * out.stats.non_finite_fraction, 3)} %`],
                  ...(cmp && "reference_image_id" in cmp
                    ? ([
                        ["PSNR vs reference", psnr(cmp)],
                        ["SSIM vs reference", fmt(cmp.ssim, 4)],
                        ["max |error|", fmt(cmp.max_abs_error, 4)],
                      ] as [string, React.ReactNode][])
                    : []),
                ]}
              />
              {cmp && "error" in cmp && <div className="text-[11.5px] text-warn">comparison skipped: {cmp.error}</div>}
              <div className="flex flex-wrap gap-2">
                <Button onClick={() => downloadDataUri(out.png, `equation_${out.size[0]}x${out.size[1]}.png`)}>download PNG</Button>
                <Button onClick={() => render(true)} disabled={busy || !!saved || Math.min(out.size[0], out.size[1]) < 8}>
                  {saved ? "saved as working image" : "use as working image"}
                </Button>
                {saved && (
                  <Link href="/image-to-equation">
                    <Button>analyse it → equation</Button>
                  </Link>
                )}
              </div>
            </div>
          </div>
        </Panel>
      )}
    </div>
  );
}

function FileTab() {
  const { setModelId, bump } = useLab();
  const [drag, setDrag] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [model, setModel] = useState<ModelSummary | null>(null);
  const [recon, setRecon] = useState<Recon | null>(null);
  const [eq, setEq] = useState<Eq | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const { busy, error, run } = useAsync();

  const go = (f: File) =>
    run(async () => {
      setFile(f);
      setModel(null);
      setRecon(null);
      setEq(null);
      const fd = new FormData();
      fd.append("file", f);
      const m = await postForm<ModelSummary>("/models/import", fd);
      setModel(m);
      setModelId(m.id);
      bump();
      const [r, e] = await Promise.all([post<Recon>("/reconstructions", { model_id: m.id }), get<Eq>(`/models/${m.id}/equation?n_terms=8&channel=0`).catch(() => null)]);
      setRecon(r);
      setEq(e);
    });

  const [h, w] = model ? model.shape : [0, 0];
  return (
    <div className="space-y-4">
      <Panel title="Equation file">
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
            const f = e.dataTransfer.files?.[0];
            if (f) go(f);
          }}
          className={`cursor-pointer border border-dashed px-4 py-8 text-center text-[12px] ${drag ? "border-accent bg-accent-soft" : "border-rule text-ink-3 hover:bg-sunk"}`}
        >
          {file ? (
            <span className="num text-ink">
              {file.name} · {bytes(file.size)}
            </span>
          ) : (
            <>
              drop an equation file here or click to choose
              <div className="num mt-1 text-[10.5px]">.json or .npz exported from Image → Equation or the Equation Explorer · any method</div>
            </>
          )}
          <input
            ref={input}
            type="file"
            accept=".json,.npz,application/json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) go(f);
              e.target.value = "";
            }}
          />
        </div>
        <div className="mt-2 text-[11.5px] text-ink-3">
          The file holds the basis description and every coefficient. The image is computed from those alone; if the file was made in this lab, the original image is used afterwards only to score the result.
          For a plain-text formula use the other tab.
        </div>
        {busy && <div className="num mt-2 text-[11.5px] text-ink-3">reading the equation and reconstructing…</div>}
        <div className="mt-2">
          <ErrorNote error={error} />
        </div>
      </Panel>
      {model && (
        <Panel
          title="Image from the equation"
          right={
            <span className="flex items-center gap-2">
              <RepBadge rep={model.representation} />
              <span className="num text-[11px] text-ink-3">
                {model.method} · {w}×{h}×{model.shape[2]} · {model.colour_space}
              </span>
            </span>
          }
        >
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1.2fr_1fr]">
            <div>{recon ? <ImagePlot src={reconUrl(recon.id)} w={w} h={h} height={340} /> : <div className="text-[12px] text-ink-3">reconstructing…</div>}</div>
            <div className="space-y-3">
              <KV
                rows={[
                  ["method", model.method],
                  ["stored numbers", model.rate.coefficient_count.toLocaleString()],
                  ["stored archive (.npz)", bytes(model.rate.model_bytes)],
                  ["decode time", recon ? `${fmt(1000 * recon.decode.decode_seconds, 3)} ms` : "—"],
                  ["inputs used", recon?.inputs?.join(", ") ?? "the model archive"],
                  ...(recon?.quality
                    ? ([
                        ["PSNR vs source image", psnr(recon.quality)],
                        ["SSIM vs source image", fmt(recon.quality.ssim, 4)],
                      ] as [string, React.ReactNode][])
                    : ([["score", "no source image in this lab — not scored"]] as [string, React.ReactNode][])),
                ]}
              />
              <div className="flex flex-wrap gap-2">
                {recon && (
                  <a href={reconUrl(recon.id)} download={`reconstruction_${model.id}.png`}>
                    <Button>download PNG</Button>
                  </a>
                )}
                <Link href="/equations">
                  <Button>open in Equation Explorer</Button>
                </Link>
                <Link href="/reconstruction">
                  <Button>Reconstruction Lab</Button>
                </Link>
              </div>
            </div>
          </div>
        </Panel>
      )}
      {eq && <EquationBlock eq={eq} />}
    </div>
  );
}
