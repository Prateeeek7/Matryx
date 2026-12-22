"use client";

// Method-specific scientific views used by §2 Extraction.

import { useEffect, useMemo, useState } from "react";
import { decode2D, get, imageUrl, type B64Array, type ImageMeta, type ModelSummary } from "@/lib/api";
import { fmt } from "@/lib/format";
import { Heatmap, ImagePlot } from "./figures";
import Plot, { SEQ } from "./Plot";
import { Panel, Select, inputCls } from "./ui";

type Spectrum = { log_magnitude: B64Array; phase: B64Array; radial_frequency: number[]; radial_power: number[]; shape: number[]; freq_x: number[]; freq_y: number[] };

function downsample(z: number[][], max: number): number[][] {
  const s = Math.ceil(Math.max(z.length, z[0]?.length ?? 0) / max);
  if (s <= 1) return z;
  const out: number[][] = [];
  for (let y = 0; y + s <= z.length; y += s) {
    const row: number[] = [];
    for (let x = 0; x + s <= z[0].length; x += s) {
      let acc = 0;
      for (let i = 0; i < s; i++) for (let j = 0; j < s; j++) acc += z[y + i][x + j];
      row.push(acc / (s * s));
    }
    out.push(row);
  }
  return out;
}

export function FourierViews({ image, model }: { image: ImageMeta; model: ModelSummary }) {
  const [ch, setCh] = useState(0);
  const [spec, setSpec] = useState<{ mag: number[][]; phase: number[][]; s: Spectrum } | null>(null);
  const [cutoff, setCutoff] = useState(0.15);
  const [dec, setDec] = useState<{ low_png: string; high_png: string; low_energy_fraction: number; max_abs_error_low_plus_high: number } | null>(null);
  const [terms, setTerms] = useState<any[]>([]);
  const [term, setTerm] = useState<{ t: any; png: string } | null>(null);
  const cs = model.colour_space;
  const [h, w] = model.shape;

  useEffect(() => {
    get<Spectrum>(`/images/${image.id}/analysis/spectrum?channel=${ch}&colour_space=${cs}&max_side=256`).then((s) => setSpec({ mag: decode2D(s.log_magnitude), phase: decode2D(s.phase), s }));
  }, [image.id, ch, cs]);
  useEffect(() => {
    const t = setTimeout(() => get<typeof dec>(`/images/${image.id}/analysis/decomposition?cutoff=${cutoff}&colour_space=${cs}`).then(setDec), 120);
    return () => clearTimeout(t);
  }, [image.id, cutoff, cs]);
  useEffect(() => {
    get<{ terms: any[] }>(`/models/${model.id}/fourier/terms?n=40&channel=${ch}`).then((r) => setTerms(r.terms));
  }, [model.id, ch]);

  const surf = useMemo(() => (spec ? downsample(spec.mag, 96) : null), [spec]);
  const fx = spec?.s.freq_x;
  const fy = spec?.s.freq_y;
  const ds = spec && spec.mag.length === fy?.length;

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <span className="label">channel</span>
        <div className="w-20">
          <Select value={ch} options={Array.from({ length: model.shape[2] }, (_, i) => i)} onChange={setCh} />
        </div>
      </div>
      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-2">
        <Panel title="log10 |F(u,v)| — centred magnitude spectrum">{spec && <Heatmap z={spec.mag} x={ds ? fx : undefined} y={ds ? fy : undefined} height={330} colorbarTitle="log10|F|" />}</Panel>
        <Panel title="3D magnitude surface (block-averaged to ≤96²)">
          {surf && (
            <Plot
              data={[{ type: "surface", z: surf, colorscale: SEQ, showscale: false, contours: { z: { show: true, usecolormap: true, project: { z: true } } } }]}
              layout={{ margin: { l: 0, r: 0, t: 0, b: 0 }, scene: { xaxis: { title: { text: "v" } }, yaxis: { title: { text: "u" } }, zaxis: { title: { text: "log10|F|" } }, camera: { eye: { x: 1.5, y: 1.4, z: 0.9 } } } }}
              height={330}
              config={{ scrollZoom: false }}
            />
          )}
        </Panel>
        <Panel title="phase φ(u,v)">{spec && <Heatmap z={spec.phase} height={300} signed colorbarTitle="rad" />}</Panel>
        <Panel title="radially averaged power spectrum">
          {spec && (
            <Plot
              data={[{ type: "scatter", mode: "lines", x: spec.s.radial_frequency, y: spec.s.radial_power, line: { color: "#1b6670", width: 1.6 } }]}
              layout={{ xaxis: { title: { text: "radial frequency (cycles/px)" } }, yaxis: { title: { text: "mean |F|²" }, type: "log" }, margin: { t: 8 } }}
              height={300}
            />
          )}
        </Panel>
      </div>
      <Panel
        title="low / high frequency decomposition (ideal radial split; low + high = image exactly)"
        right={
          <div className="flex items-center gap-2">
            <span className="num text-[11px] text-ink-3">cutoff {cutoff.toFixed(3)} × Nyquist</span>
            <input type="range" min={0.01} max={1} step={0.005} value={cutoff} onChange={(e) => setCutoff(Number(e.target.value))} className="w-40" />
          </div>
        }
      >
        {dec && (
          <>
            <div className="grid grid-cols-3 gap-2">
              <ImagePlot src={imageUrl(image.id, cs === "gray" ? "gray" : "rgb")} w={w} h={h} height={220} title="image" />
              <ImagePlot src={dec.low_png} w={w} h={h} height={220} title="low-pass" />
              <ImagePlot src={dec.high_png} w={w} h={h} height={220} title="high-pass, shown as 0.5 + 2·mean_c(high)" />
            </div>
            <div className="num mt-1 text-[11px] text-ink-3">
              low-band energy fraction {fmt(dec.low_energy_fraction, 6)} · max|image − (low + high)| = {fmt(dec.max_abs_error_low_plus_high)}
            </div>
          </>
        )}
      </Panel>
      <Panel title={`stored terms of this model, channel ${ch} (largest energy first) — click a row to view its basis contribution`}>
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1fr_280px]">
          <div className="max-h-[300px] overflow-auto">
            <table className="sci">
              <thead>
                <tr>
                  <th>#</th>
                  <th>u</th>
                  <th>v</th>
                  <th>amplitude</th>
                  <th>phase</th>
                  <th>m</th>
                  <th>energy %</th>
                </tr>
              </thead>
              <tbody>
                {terms.map((t, i) => (
                  <tr key={t.term} className={`cursor-pointer ${term?.t.term === t.term ? "sel" : ""}`} onClick={() => get<{ png: string }>(`/models/${model.id}/fourier/term/${t.term}`).then((r) => setTerm({ t, png: r.png }))}>
                    <td>{i + 1}</td>
                    <td>{t.u}</td>
                    <td>{t.v}</td>
                    <td>{fmt(t.amplitude)}</td>
                    <td>{fmt(t.phase, 3)}</td>
                    <td>{t.multiplicity}</td>
                    <td>{fmt(t.energy_fraction * 100, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div>
            {term ? (
              <>
                <ImagePlot src={term.png} w={w} h={h} height={240} />
                <div className="num mt-1 text-[11px] text-ink-2">
                  {fmt(term.t.amplitude)}·cos(2π({term.t.u}y/{h} + {term.t.v}x/{w}) {term.t.phase >= 0 ? "+" : "−"} {fmt(Math.abs(term.t.phase), 3)})
                </div>
              </>
            ) : (
              <div className="py-10 text-center text-[11.5px] text-ink-3">select a term</div>
            )}
          </div>
        </div>
      </Panel>
    </div>
  );
}

export function WaveletViews({ image, model }: { image: ImageMeta; model: ModelSummary }) {
  const [ch, setCh] = useState(0);
  const [d, setD] = useState<{ z: number[][]; boxes: any[]; bands: any[] } | null>(null);
  const p = model.params as any;
  useEffect(() => {
    get<any>(`/images/${image.id}/analysis/wavelet?wavelet=${p.wavelet}&level=${p.effective_level ?? p.level}&channel=${ch}&colour_space=${model.colour_space}`).then((r) => setD({ z: decode2D(r.mosaic), boxes: r.boxes, bands: r.bands }));
  }, [image.id, p.wavelet, p.level, p.effective_level, ch, model.colour_space]);
  const kept: number[] = model.meta.kept_per_band ?? [];
  const total: number[] = model.meta.total_per_band ?? [];
  const names = (model.basis.bands as string[]) ?? [];
  const shapes = useMemo(() => (d ? d.boxes.map((b) => ({ type: "rect", x0: b.x[0] - 0.5, x1: b.x[1] - 0.5, y0: b.y[0] - 0.5, y1: b.y[1] - 0.5, line: { color: "#c9562b", width: 1 } })) : []), [d]);
  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <span className="label">channel</span>
        <div className="w-20">
          <Select value={ch} options={Array.from({ length: model.shape[2] }, (_, i) => i)} onChange={setCh} />
        </div>
      </div>
      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-[1.2fr_1fr]">
        <Panel title={`decomposition grid — ${p.wavelet}, J=${p.effective_level} (|coef| / band max)`}>
          {d && (
            <Plot
              data={[{ type: "heatmap", z: d.z, colorscale: SEQ, showscale: false, hovertemplate: "row %{y} col %{x}<br>%{z:.3f}<extra></extra>" }]}
              layout={{ shapes, xaxis: { showgrid: false, constrain: "domain" }, yaxis: { autorange: "reversed", scaleanchor: "x", showgrid: false }, margin: { l: 36, r: 6, t: 6, b: 26 }, dragmode: "pan" }}
              height={420}
              config={{ scrollZoom: true }}
            />
          )}
        </Panel>
        <div className="space-y-4">
          <Panel title="energy per band (image)">
            {d && (
              <Plot
                data={[{ type: "bar", x: d.bands.map((b) => `${b.band}${b.band === "A" ? "" : b.level}`), y: d.bands.map((b) => b.fraction), marker: { color: "#1b6670" } }]}
                layout={{ yaxis: { type: "log", title: { text: "energy fraction" } }, margin: { t: 8, b: 40 } }}
                height={190}
              />
            )}
          </Panel>
          <Panel title="retained coefficients per band (model)">
            <Plot
              data={[
                { type: "bar", x: names, y: total, name: "total", marker: { color: "#d8d5cc" } },
                { type: "bar", x: names, y: kept, name: "retained", marker: { color: "#1b6670" } },
              ]}
              layout={{ barmode: "overlay", yaxis: { type: "log" }, margin: { t: 8, b: 40 }, legend: { x: 0.99, xanchor: "right", y: 0.99 } }}
              height={190}
            />
          </Panel>
        </div>
      </div>
    </div>
  );
}

export function SvdViews({ image, model }: { image: ImageMeta; model: ModelSummary }) {
  const [s, setS] = useState<{ channels: { singular_values: number[]; cumulative_energy: number[] }[] } | null>(null);
  useEffect(() => {
    get<any>(`/images/${image.id}/analysis/svd?colour_space=${model.colour_space}`).then(setS);
  }, [image.id, model.colour_space]);
  const ranks: number[] = model.meta.ranks ?? [];
  const cols = ["#1b6670", "#b0602a", "#4a6fa5"];
  if (!s) return null;
  return (
    <div className="grid grid-cols-1 gap-4 2xl:grid-cols-2">
      <Panel title="singular value decay σ_i">
        <Plot
          data={s.channels.map((c, k) => ({ type: "scatter", mode: "lines", y: c.singular_values, x: c.singular_values.map((_, i) => i + 1), name: `ch ${k}`, line: { color: cols[k], width: 1.4 } }))}
          layout={{ xaxis: { type: "log", title: { text: "index i" } }, yaxis: { type: "log", title: { text: "σ_i" } }, shapes: ranks.map((r, k) => ({ type: "line", x0: r, x1: r, yref: "paper", y0: 0, y1: 1, line: { color: cols[k], dash: "dot", width: 1 } })), margin: { t: 8 } }}
          height={300}
        />
      </Panel>
      <Panel title="cumulative energy Σσ² (dotted: retained rank)">
        <Plot
          data={s.channels.map((c, k) => ({ type: "scatter", mode: "lines", y: c.cumulative_energy, x: c.cumulative_energy.map((_, i) => i + 1), name: `ch ${k}`, line: { color: cols[k], width: 1.4 } }))}
          layout={{ xaxis: { type: "log", title: { text: "rank k" } }, yaxis: { title: { text: "energy fraction" }, range: [Math.min(...s.channels.map((c) => c.cumulative_energy[0])) - 0.01, 1.002] }, shapes: ranks.map((r, k) => ({ type: "line", x0: r, x1: r, yref: "paper", y0: 0, y1: 1, line: { color: cols[k], dash: "dot", width: 1 } })), margin: { t: 8 } }}
          height={300}
        />
      </Panel>
    </div>
  );
}

export function CurveViews({ image, model }: { image: ImageMeta; model: ModelSummary }) {
  const [data, setData] = useState<any | null>(null);
  const [sel, setSel] = useState<any | null>(null);
  const [h, w] = model.shape;
  useEffect(() => {
    setSel(null);
    get<any>(`/models/${model.id}/curves?limit=3000&max_points=160`).then(setData);
  }, [model.id]);
  const overlay = useMemo(() => {
    if (!data) return [];
    const xs: (number | null)[] = [];
    const ys: (number | null)[] = [];
    for (const c of data.curves) {
      for (const [x, y] of c.points) {
        xs.push(x);
        ys.push(y);
      }
      if (c.closed && c.points.length) {
        xs.push(c.points[0][0]);
        ys.push(c.points[0][1]);
      }
      xs.push(null);
      ys.push(null);
    }
    const out: any[] = [{ type: "scatter", mode: "lines", x: xs, y: ys, line: { color: "#c9562b", width: 1 }, hoverinfo: "skip", connectgaps: false }];
    if (sel) {
      out.push({ type: "scatter", mode: "lines", x: sel.points.map((p: number[]) => p[0]), y: sel.points.map((p: number[]) => p[1]), line: { color: "#1b6670", width: 3 }, hoverinfo: "skip" });
      if (data.curve_model === "bezier") {
        const P = sel.parameters as number[];
        const cx: (number | null)[] = [];
        const cy: (number | null)[] = [];
        for (let i = 0; i + 8 <= P.length; i += 8) {
          for (let j = 0; j < 4; j++) {
            cx.push(P[i + 2 * j]);
            cy.push(P[i + 2 * j + 1]);
          }
          cx.push(null);
          cy.push(null);
        }
        out.push({ type: "scatter", mode: "lines+markers", x: cx, y: cy, line: { color: "#1c1f23", width: 0.7, dash: "dot" }, marker: { size: 4, color: "#1c1f23" }, hoverinfo: "skip" });
      }
    }
    // invisible hover/click markers at each curve's first point
    out.push({ type: "scatter", mode: "markers", x: data.curves.map((c: any) => c.points[0]?.[0]), y: data.curves.map((c: any) => c.points[0]?.[1]), marker: { size: 7, color: "rgba(0,0,0,0)" }, customdata: data.curves.map((c: any) => c.index), hovertemplate: "curve %{customdata}<extra></extra>" });
    return out;
  }, [data, sel]);

  if (!data) return null;
  return (
    <div className="grid grid-cols-1 gap-4 2xl:grid-cols-[1.3fr_1fr]">
      <Panel title={`${data.count} ${data.curve_model} curves over the image (${data.mode}) — click a curve start point, or pick from the table`}>
        <ImagePlot
          src={imageUrl(image.id, model.colour_space === "gray" ? "gray" : "rgb")}
          w={w}
          h={h}
          height={460}
          overlay={overlay}
          onClick={(e) => {
            const id = e?.points?.[0]?.customdata;
            if (id !== undefined) setSel(data.curves[id]);
          }}
        />
      </Panel>
      <Panel title="curves">
        <div className="max-h-[220px] overflow-auto">
          <table className="sci">
            <thead>
              <tr>
                <th>#</th>
                <th>label</th>
                <th>hole</th>
                <th>closed</th>
                <th>{data.curve_model === "bezier" ? "segments" : data.curve_model === "polynomial" ? "—" : "knots"}</th>
                <th>params</th>
              </tr>
            </thead>
            <tbody>
              {data.curves.slice(0, 400).map((c: any) => (
                <tr key={c.index} className={`cursor-pointer ${sel?.index === c.index ? "sel" : ""}`} onClick={() => setSel(c)}>
                  <td>{c.index}</td>
                  <td>{c.label}</td>
                  <td>{c.is_hole ? "y" : ""}</td>
                  <td>{c.closed ? "y" : ""}</td>
                  <td>{c.segments}</td>
                  <td>{c.parameters.length}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {sel && (
          <div className="mt-3">
            <div className="label mb-1">curve {sel.index} parameters</div>
            <pre className="num max-h-[200px] overflow-auto border border-rule-2 bg-paper p-2 text-[10.5px] leading-snug text-ink-2">
              {data.curve_model === "bezier"
                ? chunk<number>(sel.parameters, 8)
                    .map((s: number[], i: number) => `seg ${i}: P0(${s[0]}, ${s[1]})  P1(${s[2]}, ${s[3]})  P2(${s[4]}, ${s[5]})  P3(${s[6]}, ${s[7]})`)
                    .join("\n")
                : data.curve_model === "polynomial"
                  ? `x(t) Chebyshev: ${chunk(sel.parameters, sel.parameters.length / 2)[0].join(", ")}\ny(t) Chebyshev: ${chunk(sel.parameters, sel.parameters.length / 2)[1].join(", ")}`
                  : chunk<number>(sel.parameters, 2)
                      .map((p: number[], i: number) => `v${i}: (${p[0]}, ${p[1]})`)
                      .join("\n")}
            </pre>
          </div>
        )}
      </Panel>
    </div>
  );
}

function chunk<T>(a: T[], n: number): T[][] {
  const out: T[][] = [];
  for (let i = 0; i < a.length; i += n) out.push(a.slice(i, i + n));
  return out;
}

/** Overlay of spatial structure drawn from the coefficient table (leaves, samples, GMM means). */
export function SpatialOverlay({ image, model }: { image: ImageMeta; model: ModelSummary }) {
  const [rows, setRows] = useState<number[][] | null>(null);
  const [cols, setCols] = useState<string[]>([]);
  const [total, setTotal] = useState(0);
  const [h, w] = model.shape;
  useEffect(() => {
    get<any>(`/models/${model.id}/coefficients?limit=2000&sort=index`).then((r) => {
      setRows(r.rows);
      setCols(r.columns);
      setTotal(r.total);
    });
  }, [model.id]);
  const overlay = useMemo(() => {
    if (!rows) return [];
    if (model.method === "piecewise") {
      const xs: (number | null)[] = [];
      const ys: (number | null)[] = [];
      for (const r of rows) {
        const [y, x, s] = r;
        xs.push(x - 0.5, x + s - 0.5, x + s - 0.5, x - 0.5, x - 0.5, null);
        ys.push(y - 0.5, y - 0.5, y + s - 0.5, y + s - 0.5, y - 0.5, null);
      }
      return [{ type: "scatter", mode: "lines", x: xs, y: ys, line: { color: "#c9562b", width: 0.8 }, hoverinfo: "skip" }];
    }
    if (model.method === "interpolation") return [{ type: "scatter", mode: "markers", x: rows.map((r) => r[1]), y: rows.map((r) => r[0]), marker: { size: 2.5, color: "#c9562b" }, hoverinfo: "skip" }];
    if (model.method === "gmm") {
      const wcol = cols.indexOf("weight");
      return [{ type: "scatter", mode: "markers", x: rows.map((r) => ((r[2] + 1) / 2) * w - 0.5), y: rows.map((r) => ((r[3] + 1) / 2) * h - 0.5), marker: { size: rows.map((r) => 6 + 120 * r[wcol]), color: "rgba(201,86,43,0.25)", line: { color: "#c9562b", width: 1 } }, customdata: rows.map((r) => r[wcol]), hovertemplate: "π=%{customdata:.4f}<extra></extra>" }];
    }
    return [];
  }, [rows, cols, model.method, w, h]);
  const what = { piecewise: "quadtree leaves", interpolation: "colour sample locations", gmm: "Gaussian component means (marker area ∝ π_k)" }[model.method as "gmm"];
  return (
    <Panel title={`${what} — showing ${Math.min(2000, total)} of ${total}`}>
      <ImagePlot src={imageUrl(image.id, model.colour_space === "gray" ? "gray" : "rgb")} w={w} h={h} height={440} overlay={overlay} />
    </Panel>
  );
}

export function CoefficientGrid({ model }: { model: ModelSummary }) {
  const [z, setZ] = useState<number[][] | null>(null);
  useEffect(() => {
    get<any>(`/models/${model.id}/coefficients?limit=2000&sort=index`).then((r) => {
      const rows: number[][] = r.rows.filter((x: number[]) => x[0] === 0);
      if (model.method === "rbf") {
        const ky = Math.max(...rows.map((x) => x[1])) + 1;
        const kx = Math.max(...rows.map((x) => x[2])) + 1;
        const g = Array.from({ length: ky }, () => new Array(kx).fill(0));
        rows.forEach((x) => (g[x[1]][x[2]] = x[5]));
        setZ(g);
      } else {
        const dy = Math.max(...rows.map((x) => x[1])) + 1;
        const dx = Math.max(...rows.map((x) => x[2])) + 1;
        const g = Array.from({ length: dy }, () => new Array(dx).fill(0));
        rows.forEach((x) => (g[x[1]][x[2]] = Math.log10(Math.abs(x[3]) + 1e-12)));
        setZ(g);
      }
    });
  }, [model.id, model.method]);
  if (!z) return null;
  return (
    <Panel title={model.method === "rbf" ? "Gaussian weight lattice w_ij (channel 0)" : "log10 |c_mn| Legendre coefficient matrix (channel 0; rows m = y degree)"}>
      <Heatmap z={z} height={360} signed={model.method === "rbf"} colorbarTitle={model.method === "rbf" ? "w" : "log10|c|"} />
    </Panel>
  );
}

export function DctViews({ model }: { model: ModelSummary }) {
  const uv: number[][] | null = model.meta.retention_by_frequency ?? null;
  if (!uv) return null;
  return (
    <Panel title="retention count per DCT frequency (u, v) across all blocks and channels">
      <Heatmap z={uv} height={320} colorbarTitle="blocks" />
    </Panel>
  );
}

export function PcaViews({ model }: { model: ModelSummary }) {
  const spec: number[] = model.meta.variance_spectrum ?? [];
  const n = (model.params as any).components_effective;
  return (
    <Panel title="patch-PCA variance spectrum (dark bars: retained components)">
      <Plot
        data={[{ type: "bar", x: spec.slice(0, 96).map((_, i) => i + 1), y: spec.slice(0, 96), marker: { color: spec.slice(0, 96).map((_, i) => (i < n ? "#1b6670" : "#d8d5cc")) } }]}
        layout={{ yaxis: { type: "log", title: { text: "variance fraction" } }, xaxis: { title: { text: "component" } }, margin: { t: 8 } }}
        height={280}
      />
    </Panel>
  );
}

export function CoefficientHistogram({ hist, title = "coefficient magnitude distribution" }: { hist?: { edges: number[]; counts: number[] }; title?: string }) {
  if (!hist?.edges?.length) return null;
  const centres = hist.edges.slice(0, -1).map((e, i) => (e + hist.edges[i + 1]) / 2);
  return (
    <Panel title={title}>
      <Plot data={[{ type: "bar", x: centres, y: hist.counts, marker: { color: "#1b6670" } }]} layout={{ xaxis: { title: { text: "log10 |stored value|" } }, yaxis: { title: { text: "count" } }, margin: { t: 8 } }} height={240} />
    </Panel>
  );
}

export { inputCls };
