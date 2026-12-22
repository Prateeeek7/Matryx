"use client";

import { useEffect, useMemo, useState } from "react";
import { get, type ModelSummary } from "@/lib/api";
import { bytes } from "@/lib/format";
import { useLab } from "@/lib/state";
import Plot, { DIVERGING, SEQ } from "./Plot";
import { RepBadge, Select, StatusBadge } from "./ui";

/** Raster image as a Plotly image trace: zoom, pan and (x, y) inspection. */
const dataUriCache = new Map<string, string>();

/** Plotly's image trace accepts only data URIs; fetch server PNGs once and inline them. */
function useDataUri(src: string): string | null {
  const [uri, setUri] = useState<string | null>(() => (src.startsWith("data:") ? src : dataUriCache.get(src) ?? null));
  useEffect(() => {
    if (src.startsWith("data:")) return setUri(src);
    const hit = dataUriCache.get(src);
    if (hit) return setUri(hit);
    let live = true;
    setUri(null);
    fetch(src)
      .then((r) => {
        if (!r.ok) throw new Error(`${r.status}`);
        return r.blob();
      })
      .then(
        (b) =>
          new Promise<string>((res, rej) => {
            const fr = new FileReader();
            fr.onload = () => res(String(fr.result));
            fr.onerror = rej;
            fr.readAsDataURL(b);
          }),
      )
      .then((d) => {
        if (dataUriCache.size > 64) dataUriCache.delete(dataUriCache.keys().next().value as string);
        dataUriCache.set(src, d);
        if (live) setUri(d);
      })
      .catch(() => live && setUri(null));
    return () => {
      live = false;
    };
  }, [src]);
  return uri;
}

export function ImagePlot({ src, w, h, height = 300, overlay = [], title, onClick }: { src: string; w: number; h: number; height?: number; overlay?: any[]; title?: string; onClick?: (e: any) => void }) {
  const uri = useDataUri(src);
  const data = useMemo(() => [...(uri ? [{ type: "image", source: uri, hovertemplate: "x=%{x}  y=%{y}<extra></extra>" }] : []), ...overlay], [uri, overlay]);
  const layout = useMemo(
    () => ({
      margin: { l: 34, r: 6, t: title ? 20 : 6, b: 24 },
      title: title ? { text: title, font: { size: 11 }, x: 0.01, xanchor: "left" } : undefined,
      xaxis: { range: [-0.5, w - 0.5], showgrid: false, zeroline: false, constrain: "domain" },
      yaxis: { range: [h - 0.5, -0.5], showgrid: false, zeroline: false, scaleanchor: "x", constrain: "domain" },
      showlegend: false,
      dragmode: "pan",
    }),
    [w, h, title],
  );
  return <Plot data={data} layout={layout} height={height} onClick={onClick} config={{ scrollZoom: true }} />;
}

export function Heatmap({ z, height = 300, title, colorscale = SEQ, zmin, zmax, x, y, colorbarTitle, signed = false, equal = true }: { z: number[][]; height?: number; title?: string; colorscale?: any; zmin?: number; zmax?: number; x?: number[]; y?: number[]; colorbarTitle?: string; signed?: boolean; equal?: boolean }) {
  const data = useMemo(() => {
    let lo = zmin,
      hi = zmax;
    if (signed && lo === undefined) {
      let m = 0;
      for (const r of z) for (const v of r) m = Math.max(m, Math.abs(v));
      lo = -m;
      hi = m;
    }
    return [{ type: "heatmap", z, x, y, colorscale: signed ? DIVERGING : colorscale, zmin: lo, zmax: hi, colorbar: { thickness: 9, outlinewidth: 0, title: { text: colorbarTitle ?? "", side: "right", font: { size: 10 } }, tickfont: { size: 9.5 } }, hovertemplate: "x=%{x}  y=%{y}<br>%{z:.4g}<extra></extra>" }];
  }, [z, colorscale, zmin, zmax, x, y, colorbarTitle, signed]);
  const layout = useMemo(
    () => ({
      margin: { l: 40, r: 6, t: title ? 20 : 6, b: 28 },
      title: title ? { text: title, font: { size: 11 }, x: 0.01, xanchor: "left" } : undefined,
      xaxis: { showgrid: false, zeroline: false, constrain: "domain" },
      yaxis: { showgrid: false, zeroline: false, autorange: "reversed", ...(equal ? { scaleanchor: "x" } : {}), constrain: "domain" },
      dragmode: "pan",
    }),
    [title, equal],
  );
  return <Plot data={data} layout={layout} height={height} config={{ scrollZoom: true }} />;
}

/** Models list; `loaded` is false until the first response for the current query arrives. */
export function useModelList(imageId?: string | null): { models: ModelSummary[]; loaded: boolean } {
  const { refreshKey } = useLab();
  const [state, setState] = useState<{ key: string; models: ModelSummary[] } | null>(null);
  const key = imageId ?? "*";
  useEffect(() => {
    let live = true;
    get<{ models: ModelSummary[] }>(imageId ? `/models?image_id=${imageId}` : "/models")
      .then((r) => live && setState({ key, models: r.models }))
      .catch(() => live && setState({ key, models: [] }));
    return () => {
      live = false;
    };
  }, [imageId, key, refreshKey]);
  return { models: state?.models ?? [], loaded: state?.key === key };
}

export function useModels(imageId?: string | null) {
  return useModelList(imageId).models;
}

export function describeParams(m: Pick<ModelSummary, "method" | "params">): string {
  const p = m.params as Record<string, any>;
  if (m.method === "hybrid") return `${p.base?.method} + ${p.residual?.method}`;
  const keys: Record<string, string[]> = {
    fourier: ["retention", "keep"], wavelet: ["wavelet", "level", "keep"], dct: ["block", "retention", "keep"], svd: ["rank_mode", "rank"],
    pca: ["patch", "components"], gmm: ["components"], rbf: ["centres_x", "width"], polynomial: ["degree_x", "degree_y"], piecewise: ["degree", "tolerance"],
    interpolation: ["sampling", "samples", "method"], curves: ["mode", "curve_model", "tolerance"], compressive_sensing: ["block", "ratio", "solver"],
    sparse_dictionary: ["solver", "sparsity"], raw: ["storage"],
  };
  return (keys[m.method] ?? []).map((k) => `${k}=${p[k]}`).join(" ");
}

/** Model selector for the active image (falls back to all models, e.g. imported). */
export function ModelPicker({ value, onChange }: { value: string | null; onChange: (id: string) => void }) {
  const { image } = useLab();
  const own = useModelList(image?.id);
  const all = useModelList(null);
  const ready = own.loaded && all.loaded;
  const models = useMemo(() => {
    const ids = new Set(own.models.map((m) => m.id));
    return [...own.models, ...all.models.filter((m) => !ids.has(m.id) && m.imported)];
  }, [own.models, all.models]);
  // Only fall back to the first model once both lists are in; otherwise a
  // partially loaded list would silently replace the session's active model.
  useEffect(() => {
    if (ready && models.length && (!value || !models.some((m) => m.id === value))) onChange(models[0].id);
  }, [ready, models, value, onChange]);
  if (!models.length) return <div className="text-[12px] text-ink-3">No models yet — create one in §2 Mathematical Extraction.</div>;
  const labels = Object.fromEntries(models.map((m) => [m.id, `${m.id} · ${m.method} · ${describeParams(m)} · ${bytes(m.rate.model_bytes)}${m.imported ? " · imported" : ""}`]));
  return <Select value={value ?? models[0].id} options={models.map((m) => m.id)} labels={labels} onChange={onChange} />;
}

export function ModelHeader({ m }: { m: ModelSummary }) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="num text-[12.5px] font-medium">{m.method}</span>
      <span className="num text-[11px] text-ink-3">{describeParams(m)}</span>
      <RepBadge rep={m.representation} />
      <StatusBadge status={m.status} />
      <span className="num text-[11px] text-ink-3">· {m.colour_space}</span>
    </div>
  );
}
