"use client";

import { useEffect, useMemo, useState } from "react";
import { describeParams, Heatmap, ImagePlot } from "@/components/figures";
import ParamForm, { defaults } from "@/components/ParamForm";
import Plot from "@/components/Plot";
import { Badge, Button, Empty, ErrorNote, Field, NoImage, PageHeader, Panel, Progress, RepBadge, Select, useAsync } from "@/components/ui";
import { decode2D, get, imageUrl, pollJob, post, reconUrl, type B64Array, type ExperimentRecord, type Job } from "@/lib/api";
import { bytes, colourFor, fmt, secs } from "@/lib/format";
import { useLab } from "@/lib/state";

type Cfg = { method: string; params: Record<string, unknown>; label?: string; colour_space?: string | null };
type Preset = { name: string; config: { description: string; endpoint: string; colour_space?: string; seed?: number; configs: Cfg[] } };

export default function Compare() {
  const { image, methods } = useLab();
  const [configs, setConfigs] = useState<Cfg[]>([]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [cs, setCs] = useState<"rgb" | "gray" | "ycbcr">("rgb");
  const [seed, setSeed] = useState(0);
  const [adding, setAdding] = useState("dct");
  const [addParams, setAddParams] = useState<Record<string, unknown>>({});
  const [job, setJob] = useState<Job<{ records: ExperimentRecord[] }> | null>(null);
  const [sel, setSel] = useState<number>(0);
  const { busy, error, run } = useAsync();

  useEffect(() => {
    get<{ configs: Preset[] }>("/configs").then((r) => {
      const ps = r.configs.filter((p) => p.config.endpoint.endsWith("compare"));
      setPresets(ps);
      if (ps[0]) applyPreset(ps[0]);
    });
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const addSpec = methods.find((m) => m.name === adding);
  useEffect(() => setAddParams(defaults(addSpec)), [addSpec]);

  const applyPreset = (p: Preset) => {
    setConfigs(p.config.configs);
    if (p.config.colour_space) setCs(p.config.colour_space as typeof cs);
    if (p.config.seed !== undefined) setSeed(p.config.seed);
  };

  if (!image) return <NoImage />;
  const start = () =>
    run(async () => {
      const j = await post<Job>("/experiments/compare", { image_id: image.id, colour_space: cs, seed, configs });
      setSel(0);
      await pollJob<{ records: ExperimentRecord[] }>(j.id, setJob);
    });

  const records = job?.status === "done" ? job.result?.records ?? [] : [];
  return (
    <div>
      <PageHeader index="5" title="Comparative Analysis">
        Every configuration runs on the identical normalised image and colour space, in parallel worker processes, through the full encode → archive → independent decode → score cycle. Timings are wall-clock per
        process; peak memory is the NumPy-allocation peak traced by <span className="num">tracemalloc</span> (native OpenCV/BLAS buffers are not traced).
      </PageHeader>
      <div className="grid grid-cols-1 gap-4 p-3 sm:p-6 xl:grid-cols-[400px_1fr]">
        <div className="space-y-4">
          <Panel title="Presets">
            <div className="space-y-1.5">
              {presets.map((p) => (
                <button key={p.name} onClick={() => applyPreset(p)} className="block w-full border border-rule-2 bg-paper px-2 py-1.5 text-left hover:border-accent">
                  <div className="num text-[11.5px] text-ink">{p.name}</div>
                  <div className="text-[11px] leading-snug text-ink-3">{p.config.description}</div>
                </button>
              ))}
            </div>
          </Panel>
          <Panel title={`Configurations (${configs.length})`} pad={false}>
            <table className="sci">
              <tbody>
                {configs.map((c, i) => (
                  <tr key={i}>
                    <td>
                      <div className="text-ink">{c.label ?? c.method}</div>
                      <div className="text-[10px] text-ink-3">
                        {c.method} {describeParams({ method: c.method, params: { ...defaults(methods.find((m) => m.name === c.method)), ...c.params } })}
                      </div>
                    </td>
                    <td>
                      <Button kind="ghost" onClick={() => setConfigs(configs.filter((_, j) => j !== i))}>
                        remove
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="border-t border-rule p-3">
              <Field label="add method">
                <Select value={adding} options={methods.map((m) => m.name)} onChange={setAdding} />
              </Field>
              {addSpec && (
                <div className="mt-2">
                  <ParamForm spec={addSpec} value={addParams} onChange={setAddParams} />
                </div>
              )}
              <div className="mt-2">
                <Button onClick={() => setConfigs([...configs, { method: adding, params: addParams, label: `${adding} ${describeParams({ method: adding, params: addParams })}` }])}>add configuration</Button>
              </div>
            </div>
          </Panel>
          <Panel title="Run">
            <div className="grid grid-cols-2 gap-3">
              <Field label="colour space (all configs)">
                <Select value={cs} options={["rgb", "ycbcr", "gray"] as const} onChange={setCs} />
              </Field>
              <Field label="seed">
                <input className="w-full border border-rule bg-paper px-1.5 py-[3px] num text-[11.5px]" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)} />
              </Field>
            </div>
            <div className="mt-3">
              <Button kind="primary" onClick={start} disabled={busy || !configs.length}>
                {busy ? "running…" : `Run ${configs.length} configurations`}
              </Button>
            </div>
            {job && job.status !== "done" && (
              <div className="mt-3">
                <Progress value={job.progress} label={`${job.status} · ${job.message}`} />
              </div>
            )}
            <div className="mt-2">
              <ErrorNote error={error ?? job?.error} />
            </div>
          </Panel>
        </div>
        <div className="min-w-0 space-y-4">{records.length ? <Results records={records} jobId={job!.id} imageId={image.id} shape={image.shape} sel={sel} setSel={setSel} cs={cs} /> : <Empty>Run a comparison to populate results.</Empty>}</div>
      </div>
    </div>
  );
}

function Results({ records, jobId, imageId, shape, sel, setSel, cs }: { records: ExperimentRecord[]; jobId: string; imageId: string; shape: number[]; sel: number; setSel: (i: number) => void; cs: string }) {
  const ok = records.map((r, i) => ({ r, i })).filter(({ r }) => !r.error);
  const labels = records.map((r) => r.label ?? r.method);
  const [h, w] = shape;
  const bars = (key: keyof ExperimentRecord, title: string, log = false) => ({
    data: [{ type: "bar", x: ok.map(({ r }) => r.label), y: ok.map(({ r }) => (key === "psnr" && r.psnr_infinite ? null : (r[key] as number))), marker: { color: ok.map(({ r }) => colourFor(r.label ?? r.method, labels)) }, hovertemplate: "%{x}<br>%{y:.4g}<extra></extra>" }],
    layout: { title: { text: title, font: { size: 11 }, x: 0.01, xanchor: "left" }, yaxis: { type: log ? "log" : "linear" }, xaxis: { tickangle: -30 }, margin: { t: 22, b: 90 } },
  });
  const scatter = useMemo(
    () => ({
      data: ok.map(({ r }) => ({ type: "scatter", mode: "markers+text", x: [r.bits_per_pixel], y: [r.psnr_infinite ? null : r.psnr], text: [r.label], textposition: "top center", textfont: { size: 9 }, name: r.label, marker: { size: 9, color: colourFor(r.label ?? r.method, labels), symbol: r.pareto_psnr ? "diamond" : "circle" } })),
      layout: { xaxis: { type: "log", title: { text: "bits per pixel (measured archive)" } }, yaxis: { title: { text: "PSNR (dB)" } }, showlegend: false, margin: { t: 10 } },
    }),
    [records], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const hist = useMemo(
    () => ({
      data: ok
        .filter(({ r }) => r.coefficient_histogram?.edges?.length)
        .map(({ r }) => {
          const e = r.coefficient_histogram!.edges;
          const c = r.coefficient_histogram!.counts;
          const tot = c.reduce((a, b) => a + b, 0) || 1;
          return { type: "scatter", mode: "lines", line: { shape: "hvh", width: 1.3, color: colourFor(r.label ?? r.method, labels) }, x: e.slice(0, -1).map((v, i) => (v + e[i + 1]) / 2), y: c.map((v) => v / tot), name: r.label };
        }),
      layout: { xaxis: { title: { text: "log10 |stored value|" } }, yaxis: { title: { text: "fraction" } }, margin: { t: 10 }, legend: { font: { size: 9 } } },
    }),
    [records], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const s = records[sel];
  return (
    <>
      <Panel title="Results" right={<><a href={`/api/experiments/${jobId}/export?format=csv`}><Button>CSV</Button></a><a href={`/api/experiments/${jobId}/export?format=json`}><Button>JSON</Button></a></>} pad={false}>
        <div className="overflow-auto">
          <table className="sci">
            <thead>
              <tr>
                <th>configuration</th>
                <th>class</th>
                <th>MSE</th>
                <th>RMSE</th>
                <th>PSNR</th>
                <th>SSIM</th>
                <th>MAE</th>
                <th>bytes</th>
                <th>CR</th>
                <th>bpp</th>
                <th>retained %</th>
                <th>encode</th>
                <th>decode</th>
                <th>peak mem</th>
              </tr>
            </thead>
            <tbody>
              {records.map((r, i) =>
                r.error ? (
                  <tr key={i}>
                    <td>{r.label}</td>
                    <td colSpan={13} style={{ textAlign: "left", color: "var(--color-err)" }}>
                      {r.error}
                    </td>
                  </tr>
                ) : (
                  <tr key={i} className={`cursor-pointer ${i === sel ? "sel" : ""}`} onClick={() => setSel(i)}>
                    <td>
                      <span className="mr-1.5 inline-block h-2 w-2" style={{ background: colourFor(r.label ?? r.method, labels) }} />
                      {r.label} {r.pareto_psnr && <Badge tone="accent">pareto</Badge>} {r.status === "research_preview" && <Badge tone="warn">preview</Badge>}
                    </td>
                    <td>
                      <RepBadge rep={r.representation} />
                    </td>
                    <td>{fmt(r.mse, 4)}</td>
                    <td>{fmt(r.rmse, 4)}</td>
                    <td>{r.psnr_infinite ? "∞" : fmt(r.psnr, 4)}</td>
                    <td>{fmt(r.ssim, 4)}</td>
                    <td>{fmt(r.mae, 4)}</td>
                    <td>{bytes(r.model_bytes)}</td>
                    <td>{fmt(r.compression_ratio, 3)}</td>
                    <td>{fmt(r.bits_per_pixel, 3)}</td>
                    <td>{fmt(r.retained_coefficient_pct, 3)}</td>
                    <td>{secs(r.encode_seconds)}</td>
                    <td>{secs(r.decode_seconds)}</td>
                    <td>{bytes(r.encode_peak_bytes ?? null)}</td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
        </div>
      </Panel>
      <Panel title="Reconstructions (click to inspect)">
        <div className="grid grid-cols-2 gap-2 md:grid-cols-3 2xl:grid-cols-5">
          {records.map((r, i) =>
            r.recon_id ? (
              <button key={i} onClick={() => setSel(i)} className={`border p-1 text-left ${i === sel ? "border-accent" : "border-rule-2 hover:border-rule"}`}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={reconUrl(r.recon_id)} alt={r.label} className="w-full [image-rendering:pixelated]" />
                <div className="num mt-1 truncate text-[10.5px] text-ink">{r.label}</div>
                <div className="num text-[10px] text-ink-3">
                  {r.psnr_infinite ? "∞" : fmt(r.psnr, 4)} dB · {fmt(r.ssim, 3)} · {bytes(r.model_bytes)}
                </div>
              </button>
            ) : null,
          )}
        </div>
      </Panel>
      {s && !s.error && s.recon_id && <Selected r={s} imageId={imageId} w={w} h={h} cs={cs} />}
      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-2">
        <Panel title="rate vs quality (◆ = Pareto-optimal in this set)">
          <Plot data={scatter.data} layout={scatter.layout} height={320} />
        </Panel>
        <Panel title="coefficient distributions">
          <Plot data={hist.data} layout={hist.layout} height={320} />
        </Panel>
        <Panel title="PSNR">{(() => { const b = bars("psnr", "PSNR (dB)"); return <Plot data={b.data} layout={b.layout} height={280} />; })()}</Panel>
        <Panel title="SSIM">{(() => { const b = bars("ssim", "SSIM"); return <Plot data={b.data} layout={b.layout} height={280} />; })()}</Panel>
        <Panel title="compression ratio">{(() => { const b = bars("compression_ratio", "raster bytes / archive bytes", true); return <Plot data={b.data} layout={b.layout} height={280} />; })()}</Panel>
        <Panel title="processing time">
          <Plot
            data={[
              { type: "bar", name: "encode", x: ok.map(({ r }) => r.label), y: ok.map(({ r }) => r.encode_seconds), marker: { color: "#1b6670" } },
              { type: "bar", name: "decode", x: ok.map(({ r }) => r.label), y: ok.map(({ r }) => r.decode_seconds), marker: { color: "#b0602a" } },
            ]}
            layout={{ barmode: "group", yaxis: { type: "log", title: { text: "seconds" } }, xaxis: { tickangle: -30 }, margin: { t: 10, b: 90 } }}
            height={280}
          />
        </Panel>
        <Panel title="memory (traced NumPy peak)">{(() => { const b = bars("encode_peak_bytes", "encode peak bytes", true); return <Plot data={b.data} layout={b.layout} height={280} />; })()}</Panel>
      </div>
    </>
  );
}

function Selected({ r, imageId, w, h, cs }: { r: ExperimentRecord; imageId: string; w: number; h: number; cs: string }) {
  const [abs, setAbs] = useState<number[][] | null>(null);
  const [signed, setSigned] = useState<number[][] | null>(null);
  const [spec, setSpec] = useState<number[][] | null>(null);
  useEffect(() => {
    setAbs(null);
    Promise.all([get<{ map: B64Array }>(`/reconstructions/${r.recon_id}/error?kind=abs`), get<{ map: B64Array }>(`/reconstructions/${r.recon_id}/error?kind=signed`), get<{ log_magnitude: B64Array }>(`/reconstructions/${r.recon_id}/spectrum`)]).then(([a, s, sp]) => {
      setAbs(decode2D(a.map));
      setSigned(decode2D(s.map));
      setSpec(decode2D(sp.log_magnitude));
    });
  }, [r.recon_id]);
  return (
    <Panel title={`${r.label} — ${r.method}`} right={<span className="num text-[11px] text-ink-3">model {r.model_id} · recon {r.recon_id}</span>}>
      <div className="grid grid-cols-2 gap-2 2xl:grid-cols-5">
        <ImagePlot src={imageUrl(imageId, cs === "gray" ? "gray" : "rgb")} w={w} h={h} height={230} title="original" />
        <ImagePlot src={reconUrl(r.recon_id!)} w={w} h={h} height={230} title="reconstruction" />
        {abs && <Heatmap z={abs} height={230} title="absolute error (channel mean)" />}
        {signed && <Heatmap z={signed} height={230} title="difference Î − I (channel mean)" signed />}
        {spec && <Heatmap z={spec} height={230} title="log10 |F| of reconstruction" />}
      </div>
      {r.cache && r.cache.length > 0 && <div className="num mt-1 text-[10.5px] text-ink-3">intermediates: {r.cache.map((c) => `${c.intermediate} (${c.hit ? "cached" : "computed"})`).join(", ")}</div>}
    </Panel>
  );
}
