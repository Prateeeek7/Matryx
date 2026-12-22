"use client";

import { useEffect, useMemo, useState } from "react";
import { ImagePlot } from "@/components/figures";
import Plot from "@/components/Plot";
import { Badge, Button, ErrorNote, Field, KV, PageHeader, Panel, Select, inputCls, useAsync } from "@/components/ui";
import { get, imageUrl, post, postForm, type ImageMeta } from "@/lib/api";
import { fmt } from "@/lib/format";
import { useLab } from "@/lib/state";

type Sample = { name: string; category: string; description: string; shape: number[] };
type Dist = { channels: { channel: string; hist: number[]; edges: number[]; gmm_grid: number[]; gmm_pdf: number[]; gmm: { weights: number[]; means: number[]; stds: number[] }; mean: number; std: number; skewness: number; kurtosis: number; entropy_bits: number }[] };

const CH_COLOURS: Record<string, string> = { R: "#9c3434", G: "#2f7d5b", B: "#2f5f8a", Y: "#1c1f23", Cb: "#2f5f8a", Cr: "#9c3434", L: "#1c1f23" };

export default function Workspace() {
  const { image, setImage, bump } = useLab();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [images, setImages] = useState<ImageMeta[]>([]);
  const [maxDim, setMaxDim] = useState(256);
  const [align, setAlign] = useState(8);
  const [gray, setGray] = useState(false);
  const { busy, error, run } = useAsync();

  const refresh = () => get<{ images: ImageMeta[] }>("/images").then((r) => setImages(r.images));
  useEffect(() => {
    get<{ samples: Sample[] }>("/samples").then((r) => setSamples(r.samples)).catch(() => {});
    refresh();
  }, []);

  const opts = { max_dim: maxDim, align, force_gray: gray };
  const loadSample = (name: string) =>
    run(async () => {
      const m = await post<ImageMeta>(`/samples/${name}/load`, opts);
      setImage(m);
      bump();
      refresh();
    });
  const upload = (f: File) =>
    run(async () => {
      const fd = new FormData();
      fd.append("file", f);
      fd.append("max_dim", String(maxDim));
      fd.append("align", String(align));
      fd.append("force_gray", String(gray));
      const m = await postForm<ImageMeta>("/images", fd);
      setImage(m);
      bump();
      refresh();
    });

  return (
    <div>
      <PageHeader index="1" title="Image Workspace">
        Input validation and normalisation. Every algorithm in the laboratory operates on the identical normalised array: Lanczos-downsampled to the working size, centre-cropped to a multiple of the block
        alignment, and held as float64 in [0, 1].
      </PageHeader>
      <div className="grid grid-cols-1 gap-4 p-3 sm:p-6 xl:grid-cols-[340px_1fr]">
        <div className="space-y-4">
          <Panel title="Normalisation">
            <div className="grid grid-cols-2 gap-3">
              <Field label="max dimension (px)">
                <Select value={maxDim} options={[64, 96, 128, 192, 256, 384, 512, 768, 1024]} onChange={setMaxDim} />
              </Field>
              <Field label="alignment (px)">
                <Select value={align} options={[1, 2, 4, 8, 16, 32]} onChange={setAlign} />
              </Field>
            </div>
            <label className="mt-2.5 flex items-center gap-2 text-[12px] text-ink-2">
              <input type="checkbox" checked={gray} onChange={(e) => setGray(e.target.checked)} /> convert to single-channel luminance
            </label>
            <div className="mt-1.5 text-[11px] leading-snug text-ink-3">Larger working sizes increase computation roughly as O(N log N) for FFT/DWT and O(N^1.5) for SVD; 256 px is the default experimental size.</div>
          </Panel>
          <Panel title="Upload">
            <label
              className="flex h-24 cursor-pointer flex-col items-center justify-center border border-dashed border-rule bg-paper text-[12px] text-ink-3 hover:border-accent"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const f = e.dataTransfer.files?.[0];
                if (f) upload(f);
              }}
            >
              <span>drop an image or click to choose</span>
              <span className="num mt-1 text-[10.5px]">PNG JPEG TIFF BMP WEBP GIF · ≤ 25 MiB · ≤ 60 MP</span>
              <input type="file" accept="image/*" className="hidden" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
            </label>
            <div className="mt-2">
              <ErrorNote error={error} />
            </div>
          </Panel>
          <Panel title="Sample dataset" pad={false}>
            <table className="sci">
              <tbody>
                {samples.map((s) => (
                  <tr key={s.name} className="cursor-pointer" onClick={() => !busy && loadSample(s.name)} title={s.description}>
                    <td>
                      <span className="text-ink">{s.name}</span>
                    </td>
                    <td style={{ textAlign: "left" }}>
                      <Badge>{s.category.replace("_", " ")}</Badge>
                    </td>
                    <td>{s.shape.slice(0, 2).reverse().join("×")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
          <Panel title="Session images" pad={false}>
            <table className="sci">
              <tbody>
                {images.slice(0, 12).map((m) => (
                  <tr key={m.id} className={`cursor-pointer ${image?.id === m.id ? "sel" : ""}`} onClick={() => setImage(m)}>
                    <td>{m.name}</td>
                    <td>{m.shape.join("×")}</td>
                    <td className="text-ink-3">{m.id}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        </div>
        <div className="space-y-4">{image ? <ImageDetail image={image} /> : <Panel title="Working image"><div className="py-16 text-center text-ink-3">Load a sample or upload an image.</div></Panel>}</div>
      </div>
    </div>
  );
}

function ImageDetail({ image }: { image: ImageMeta }) {
  const [cs, setCs] = useState<"rgb" | "ycbcr" | "gray">("rgb");
  const [dist, setDist] = useState<Dist | null>(null);
  const [sigma, setSigma] = useState(1.5);
  const [edges, setEdges] = useState<{ png: string; edge_pixels: number; fraction: number } | null>(null);
  const [h, w, c] = image.shape;

  useEffect(() => {
    setDist(null);
    get<Dist>(`/images/${image.id}/analysis/distribution?colour_space=${cs}`).then(setDist);
  }, [image.id, cs]);
  useEffect(() => {
    const t = setTimeout(() => get<typeof edges>(`/images/${image.id}/analysis/edges?sigma=${sigma}`).then(setEdges), 150);
    return () => clearTimeout(t);
  }, [image.id, sigma]);

  const distData = useMemo(() => {
    if (!dist) return [];
    return dist.channels.flatMap((ch) => {
      const col = CH_COLOURS[ch.channel] ?? "#1b6670";
      const centres = ch.edges.slice(0, -1).map((e, i) => (e + ch.edges[i + 1]) / 2);
      return [
        { type: "bar", x: centres, y: ch.hist, name: `${ch.channel} histogram`, marker: { color: col, opacity: 0.28 }, width: 1 / 64 },
        { type: "scatter", mode: "lines", x: ch.gmm_grid, y: ch.gmm_pdf, name: `${ch.channel} GMM (${ch.gmm.weights.length})`, line: { color: col, width: 1.5 } },
      ];
    });
  }, [dist]);

  return (
    <>
      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-2">
        <Panel title="Normalised image" right={<span className="num text-[11px] text-ink-3">{image.id}</span>}>
          <ImagePlot src={imageUrl(image.id)} w={w} h={h} height={360} />
        </Panel>
        <Panel title="Provenance and normalisation">
          <KV
            rows={[
              ["name", image.name],
              ["category", image.category ?? "upload"],
              ["source format", image.source_format],
              ["source size (W×H)", image.source_size.join("×")],
              ["working shape (H×W×C)", image.shape.join("×")],
              ["pixels", (h * w).toLocaleString()],
              ["8-bit raster bytes", (h * w * c).toLocaleString()],
              ["content digest (sha256/8-bit)", image.digest],
            ]}
          />
          <div className="label mt-3 mb-1">applied steps</div>
          <ol className="num space-y-0.5 text-[11px] text-ink-2">
            {image.normalisation.steps.map((s, i) => (
              <li key={i}>
                {i + 1}. {s}
              </li>
            ))}
          </ol>
        </Panel>
      </div>
      <Panel
        title="Intensity distribution model"
        right={
          <div className="w-28">
            <Select value={cs} options={["rgb", "ycbcr", "gray"] as const} onChange={setCs} />
          </div>
        }
      >
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1fr_380px]">
          <Plot data={distData} layout={{ barmode: "overlay", xaxis: { title: { text: "intensity" }, range: [0, 1] }, yaxis: { title: { text: "density" } }, margin: { t: 8 } }} height={260} />
          <table className="sci self-start">
            <thead>
              <tr>
                <th>ch</th>
                <th>mean</th>
                <th>std</th>
                <th>skew</th>
                <th>kurt</th>
                <th>H (bits)</th>
              </tr>
            </thead>
            <tbody>
              {dist?.channels.map((d) => (
                <tr key={d.channel}>
                  <td>{d.channel}</td>
                  <td>{fmt(d.mean)}</td>
                  <td>{fmt(d.std)}</td>
                  <td>{fmt(d.skewness, 3)}</td>
                  <td>{fmt(d.kurtosis, 3)}</td>
                  <td>{fmt(d.entropy_bits, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-1 text-[11px] text-ink-3">Bars: normalised 64-bin histogram. Lines: 3-component 1-D Gaussian mixture fitted by EM (seed 0). Entropy of the 256-bin histogram.</div>
      </Panel>
      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-2">
        <Panel title="Colour spaces">
          <div className="grid grid-cols-2 gap-2">
            <ImagePlot src={imageUrl(image.id)} w={w} h={h} height={220} title="display (RGB)" />
            <ImagePlot src={imageUrl(image.id, "gray")} w={w} h={h} height={220} title="luminance Y (BT.601)" />
          </div>
        </Panel>
        <Panel
          title="Canny edge map"
          right={
            <div className="flex items-center gap-2">
              <span className="num text-[11px] text-ink-3">σ={sigma.toFixed(2)}</span>
              <input type="range" min={0.4} max={5} step={0.05} value={sigma} onChange={(e) => setSigma(Number(e.target.value))} className={`${inputCls} !w-32 !border-0 !bg-transparent`} />
            </div>
          }
        >
          {edges && (
            <>
              <ImagePlot src={edges.png} w={w} h={h} height={220} />
              <div className="num mt-1 text-[11px] text-ink-3">
                {edges.edge_pixels.toLocaleString()} edge pixels ({(edges.fraction * 100).toFixed(2)}%) · hysteresis at gradient quantiles 0.75 / 0.90
              </div>
            </>
          )}
        </Panel>
      </div>
    </>
  );
}
