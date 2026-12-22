"use client";

import { useEffect, useMemo, useState } from "react";
import ParamForm, { defaults } from "@/components/ParamForm";
import Plot from "@/components/Plot";
import { Badge, Button, Empty, ErrorNote, Field, NoImage, PageHeader, Panel, Progress, RepBadge, Select, Tabs, inputCls, useAsync } from "@/components/ui";
import { get, pollJob, post, type ExperimentRecord, type Job } from "@/lib/api";
import { bytes, colourFor, fmt, secs } from "@/lib/format";
import { useLab } from "@/lib/state";

const TABS = [
  { key: "rd", label: "Rate-distortion" },
  { key: "search", label: "Target optimisation" },
  { key: "alloc", label: "Coefficient allocation" },
  { key: "colour", label: "RGB vs gray vs YCbCr" },
  { key: "history", label: "History & configurations" },
];

export default function Experiments() {
  const { image } = useLab();
  const [tab, setTab] = useState("rd");
  if (!image) return <NoImage />;
  return (
    <div>
      <PageHeader index="6" title="Experiments">
        Parameter sweeps and optimisation. Each point is an actual encode → archive → independent decode → score run; nothing is interpolated. Stochastic methods use the stated seed; configurations are exportable
        as JSON and re-runnable.
      </PageHeader>
      <div className="px-3 pt-3 sm:px-6">
        <Tabs tabs={TABS} value={tab} onChange={setTab} />
      </div>
      <div className="p-3 sm:p-6">
        {tab === "rd" && <RD />}
        {tab === "search" && <Search />}
        {tab === "alloc" && <Allocation />}
        {tab === "colour" && <ColourStudy />}
        {tab === "history" && <History />}
      </div>
    </div>
  );
}

function download(name: string, obj: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

function useJob<T>() {
  const [job, setJob] = useState<Job<T> | null>(null);
  const { busy, error, run } = useAsync();
  const start = (path: string, body: unknown) =>
    run(async () => {
      const j = await post<Job>(path, body);
      await pollJob<T>(j.id, setJob);
    });
  return { job, busy, error, start, setJob };
}

// ------------------------------------------------------------------ RD
function RD() {
  const { image, methods } = useLab();
  const swept = methods.filter((m) => m.budget);
  const [sel, setSel] = useState<string[]>(["fourier", "wavelet", "dct", "svd"]);
  const [points, setPoints] = useState(8);
  const [cs, setCs] = useState<"rgb" | "ycbcr" | "gray">("ycbcr");
  const [seed, setSeed] = useState(0);
  const [yKey, setYKey] = useState<"psnr" | "ssim" | "mse">("psnr");
  const { job, busy, error, start } = useJob<{ records: ExperimentRecord[]; knee: { label: string; budget_value: number } | null }>();
  const request = { image_id: image!.id, colour_space: cs, seed, points, configs: sel.map((m) => ({ method: m, params: {} })) };

  const recs = (job?.status === "done" && job.result?.records) || [];
  const labels = sel;
  const figure = useMemo(() => {
    const ok = recs.filter((r) => !r.error && (yKey !== "psnr" || r.psnr != null));
    const byM: Record<string, ExperimentRecord[]> = {};
    ok.forEach((r) => (byM[r.label ?? r.method] ??= []).push(r));
    const traces: any[] = Object.entries(byM).map(([m, rs]) => {
      rs.sort((a, b) => (a.bits_per_pixel ?? 0) - (b.bits_per_pixel ?? 0));
      return {
        type: "scatter",
        mode: "lines+markers",
        name: m,
        x: rs.map((r) => r.bits_per_pixel),
        y: rs.map((r) => r[yKey]),
        marker: { size: 6, color: colourFor(m, labels) },
        line: { width: 1.4, color: colourFor(m, labels) },
        customdata: rs.map((r) => [r.budget_param, r.budget_value, r.model_bytes, r.retained_coefficient_pct]),
        hovertemplate: `${m}<br>%{customdata[0]}=%{customdata[1]}<br>bpp=%{x:.4f}<br>${yKey}=%{y:.4f}<br>bytes=%{customdata[2]}<br>retained=%{customdata[3]:.3f}%<extra></extra>`,
      };
    });
    const pk = yKey === "ssim" ? "pareto_ssim" : "pareto_psnr";
    const front = ok.filter((r) => r[pk as "pareto_psnr"]).sort((a, b) => (a.bits_per_pixel ?? 0) - (b.bits_per_pixel ?? 0));
    if (yKey !== "mse" && front.length) traces.push({ type: "scatter", mode: "lines", name: "Pareto front", x: front.map((r) => r.bits_per_pixel), y: front.map((r) => r[yKey]), line: { color: "#1c1f23", width: 1, dash: "dot" }, hoverinfo: "skip" });
    return { traces };
  }, [recs, yKey]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[320px_1fr]">
      <div className="space-y-4">
        <Panel title="Methods to sweep">
          <div className="space-y-1">
            {swept.map((m) => (
              <label key={m.name} className="flex items-center gap-2 text-[12px]">
                <input type="checkbox" checked={sel.includes(m.name)} onChange={(e) => setSel(e.target.checked ? [...sel, m.name] : sel.filter((x) => x !== m.name))} />
                <span className="text-ink">{m.name}</span>
                <span className="num text-[10.5px] text-ink-3">{m.budget}</span>
                {m.status === "research_preview" && <Badge tone="warn">preview</Badge>}
              </label>
            ))}
          </div>
        </Panel>
        <Panel title="Sweep">
          <div className="grid grid-cols-2 gap-3">
            <Field label="points / method">
              <Select value={points} options={[3, 4, 5, 6, 8, 10, 12]} onChange={setPoints} />
            </Field>
            <Field label="colour space">
              <Select value={cs} options={["rgb", "ycbcr", "gray"] as const} onChange={setCs} />
            </Field>
            <Field label="seed">
              <input className={inputCls} value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)} />
            </Field>
          </div>
          <div className="mt-3 flex flex-wrap gap-2">
            <Button kind="primary" onClick={() => start("/experiments/rate-distortion", request)} disabled={busy || !sel.length}>
              {busy ? "sweeping…" : "Run sweep"}
            </Button>
            <Button onClick={() => download(`e2i_rd_config.json`, { endpoint: "/api/experiments/rate-distortion", ...request, image_id: undefined, image_digest: image!.digest })}>export config</Button>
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
      <div className="min-w-0 space-y-4">
        {recs.length ? (
          <>
            <Panel
              title="rate-distortion curves"
              right={
                <>
                  <div className="w-28">
                    <Select value={yKey} options={["psnr", "ssim", "mse"] as const} onChange={setYKey} />
                  </div>
                  <a href={`/api/experiments/${job!.id}/export?format=csv`}>
                    <Button>CSV</Button>
                  </a>
                  <a href={`/api/experiments/${job!.id}/export?format=json`}>
                    <Button>JSON</Button>
                  </a>
                </>
              }
            >
              <Plot data={figure.traces} layout={{ xaxis: { type: "log", title: { text: "rate: bits per pixel (archive bytes × 8 / HW)" } }, yaxis: { type: yKey === "mse" ? "log" : "linear", title: { text: yKey.toUpperCase() } }, margin: { t: 10 } }} height={420} />
              <div className="num text-[11px] text-ink-3">
                {recs.filter((r) => r.error).length} failed points · knee of the Pareto front: {job?.result?.knee ? `${job.result.knee.label} @ ${job.result.knee.budget_value}` : "—"} · dotted line = non-dominated set across all methods
              </div>
            </Panel>
            <Panel title="sweep points" pad={false}>
              <div className="max-h-[360px] overflow-auto">
                <table className="sci">
                  <thead>
                    <tr>
                      <th>method</th>
                      <th>budget</th>
                      <th>bytes</th>
                      <th>bpp</th>
                      <th>retained %</th>
                      <th>PSNR</th>
                      <th>SSIM</th>
                      <th>MSE</th>
                      <th>time</th>
                      <th>front</th>
                    </tr>
                  </thead>
                  <tbody>
                    {recs.map((r, i) => (
                      <tr key={i}>
                        <td>{r.label}</td>
                        <td>
                          {r.budget_param}={fmt(r.budget_value ?? null)}
                        </td>
                        {r.error ? (
                          <td colSpan={8} style={{ textAlign: "left", color: "var(--color-err)" }}>
                            {r.error}
                          </td>
                        ) : (
                          <>
                            <td>{bytes(r.model_bytes)}</td>
                            <td>{fmt(r.bits_per_pixel, 4)}</td>
                            <td>{fmt(r.retained_coefficient_pct, 4)}</td>
                            <td>{r.psnr_infinite ? "∞" : fmt(r.psnr, 4)}</td>
                            <td>{fmt(r.ssim, 4)}</td>
                            <td>{fmt(r.mse, 4)}</td>
                            <td>{secs(r.wall_seconds)}</td>
                            <td>{r.pareto_psnr ? "◆" : ""}</td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </>
        ) : (
          <Empty>Select methods and run a sweep. Budgets come from each method&apos;s budget parameter (Overview → catalogue).</Empty>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ search
function Search() {
  const { image, methods } = useLab();
  const swept = methods.filter((m) => m.budget);
  const [method, setMethod] = useState("wavelet");
  const spec = methods.find((m) => m.name === method);
  const [params, setParams] = useState<Record<string, unknown>>({});
  const [metric, setMetric] = useState<"psnr" | "ssim" | "mse" | "model_bytes" | "compression_ratio">("psnr");
  const [value, setValue] = useState(30);
  const [cs, setCs] = useState<"rgb" | "ycbcr" | "gray">("rgb");
  const { job, busy, error, start } = useJob<any>();
  useEffect(() => setParams(defaults(spec)), [spec]);
  const res = job?.status === "done" ? job.result : null;
  const trace: ExperimentRecord[] = res?.trace ?? [];
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[380px_1fr]">
      <div className="space-y-4">
        <Panel title="Objective">
          <div className="grid grid-cols-2 gap-3">
            <Field label="method">
              <Select value={method} options={swept.map((m) => m.name)} onChange={setMethod} />
            </Field>
            <Field label="colour space">
              <Select value={cs} options={["rgb", "ycbcr", "gray"] as const} onChange={setCs} />
            </Field>
            <Field label="target metric">
              <Select value={metric} options={["psnr", "ssim", "mse", "model_bytes", "compression_ratio"] as const} onChange={setMetric} />
            </Field>
            <Field label={metric === "model_bytes" ? "≤ value" : metric === "mse" ? "≤ value" : "≥ value"}>
              <input className={inputCls} value={value} onChange={(e) => setValue(Number(e.target.value) || 0)} />
            </Field>
          </div>
          <div className="mt-2 text-[11px] leading-snug text-ink-3">
            {metric === "model_bytes" ? "Finds the best-quality representation whose archive fits the byte budget." : "Finds the smallest archive meeting the quality target."} Bisection on <span className="num">{spec?.budget}</span>, every evaluation is a full encode/decode.
          </div>
        </Panel>
        {spec && (
          <Panel title="Fixed parameters">
            <ParamForm spec={spec} value={params} onChange={setParams} exclude={spec.budget ? [spec.budget] : []} />
            <div className="mt-3">
              <Button kind="primary" disabled={busy} onClick={() => start("/experiments/search", { image_id: image!.id, method, params: Object.fromEntries(Object.entries(params).filter(([k]) => k !== spec.budget)), target_metric: metric, target_value: value, colour_space: cs })}>
                {busy ? "optimising…" : "Optimise"}
              </Button>
            </div>
            {job && job.status !== "done" && (
              <div className="mt-3">
                <Progress value={job.progress} label={job.message} />
              </div>
            )}
            <ErrorNote error={error ?? job?.error} />
          </Panel>
        )}
      </div>
      <div className="min-w-0 space-y-4">
        {res ? (
          <>
            <Panel title={res.found ? "result" : "target not met"}>
              {res.found ? (
                <div className="num grid grid-cols-2 gap-x-6 gap-y-1 text-[12px] lg:grid-cols-4">
                  <div>
                    <span className="text-ink-3">{res.best.budget_param} = </span>
                    {fmt(res.best.budget_value, 5)}
                  </div>
                  <div>
                    <span className="text-ink-3">bytes </span>
                    {bytes(res.best.model_bytes)}
                  </div>
                  <div>
                    <span className="text-ink-3">PSNR </span>
                    {res.best.psnr_infinite ? "∞" : fmt(res.best.psnr, 4)}
                  </div>
                  <div>
                    <span className="text-ink-3">SSIM </span>
                    {fmt(res.best.ssim, 4)}
                  </div>
                  <div>
                    <span className="text-ink-3">evaluations </span>
                    {trace.length}
                  </div>
                  <div>
                    <span className="text-ink-3">quality monotone in rate </span>
                    {String(res.monotone_in_rate)}
                  </div>
                </div>
              ) : (
                <div className="text-[12px] text-err">{res.reason}</div>
              )}
            </Panel>
            <Panel title="search trace (green = satisfies target)">
              <Plot
                data={[
                  {
                    type: "scatter",
                    mode: "markers+text",
                    x: trace.map((t) => t.model_bytes),
                    y: trace.map((t) => (metric === "model_bytes" || metric === "compression_ratio" ? t.psnr : (t as any)[metric])),
                    text: trace.map((_, i) => String(i + 1)),
                    textposition: "top center",
                    textfont: { size: 9 },
                    marker: { size: 9, color: trace.map((t) => (t.satisfies ? "#2b8577" : "#9c3434")) },
                    customdata: trace.map((t) => t.budget_value),
                    hovertemplate: "budget=%{customdata}<br>bytes=%{x}<br>%{y:.4f}<extra></extra>",
                  },
                ]}
                layout={{
                  xaxis: { type: "log", title: { text: "archive bytes" } },
                  yaxis: { title: { text: metric === "model_bytes" || metric === "compression_ratio" ? "PSNR" : metric.toUpperCase() } },
                  shapes:
                    metric === "model_bytes"
                      ? [{ type: "line", x0: value, x1: value, yref: "paper", y0: 0, y1: 1, line: { dash: "dot", color: "#1c1f23", width: 1 } }]
                      : metric !== "compression_ratio"
                        ? [{ type: "line", y0: value, y1: value, xref: "paper", x0: 0, x1: 1, line: { dash: "dot", color: "#1c1f23", width: 1 } }]
                        : [],
                  margin: { t: 10 },
                }}
                height={360}
              />
            </Panel>
          </>
        ) : (
          <Empty>Set a target and optimise.</Empty>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ allocation
function Allocation() {
  const { image } = useLab();
  const [method, setMethod] = useState<"fourier" | "wavelet" | "dct">("dct");
  const [keep, setKeep] = useState(0.05);
  const [cs, setCs] = useState<"rgb" | "ycbcr">("ycbcr");
  const { job, busy, error, start } = useJob<{ records: (ExperimentRecord & { allocation: string })[] }>();
  const recs = job?.status === "done" ? job.result?.records ?? [] : [];
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[320px_1fr]">
      <Panel title="Study">
        <div className="space-y-2.5">
          <Field label="method">
            <Select value={method} options={["fourier", "wavelet", "dct"] as const} onChange={setMethod} />
          </Field>
          <Field label="keep fraction">
            <input className={inputCls} value={keep} onChange={(e) => setKeep(Number(e.target.value) || 0.05)} />
          </Field>
          <Field label="colour space">
            <Select value={cs} options={["ycbcr", "rgb"] as const} onChange={setCs} />
          </Field>
          <Button kind="primary" disabled={busy} onClick={() => start("/experiments/allocation", { image_id: image!.id, method, params: { keep }, colour_space: cs })}>
            {busy ? "running…" : "Compare allocations"}
          </Button>
          <ErrorNote error={error ?? job?.error} />
          <div className="text-[11px] leading-snug text-ink-3">
            global: one top-k budget shared across all channels — for an orthonormal basis this minimises total squared error (Parseval). per_channel: the same fraction in every channel.
          </div>
        </div>
      </Panel>
      {recs.length ? (
        <Panel title="result" pad={false}>
          <table className="sci">
            <thead>
              <tr>
                <th>allocation</th>
                <th>PSNR</th>
                <th>SSIM</th>
                <th>MSE</th>
                <th>bytes</th>
                <th>retained %</th>
              </tr>
            </thead>
            <tbody>
              {recs.map((r) => (
                <tr key={r.allocation}>
                  <td>{r.allocation}</td>
                  <td>{fmt(r.psnr, 5)}</td>
                  <td>{fmt(r.ssim, 5)}</td>
                  <td>{fmt(r.mse, 5)}</td>
                  <td>{bytes(r.model_bytes)}</td>
                  <td>{fmt(r.retained_coefficient_pct, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      ) : (
        <Empty>Run the allocation study.</Empty>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ colour
function ColourStudy() {
  const { image, methods } = useLab();
  const [method, setMethod] = useState("wavelet");
  const spec = methods.find((m) => m.name === method);
  const [params, setParams] = useState<Record<string, unknown>>({});
  useEffect(() => setParams(defaults(spec)), [spec]);
  const { job, busy, error, start } = useJob<{ records: ExperimentRecord[] }>();
  const recs = job?.status === "done" ? job.result?.records ?? [] : [];
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[380px_1fr]">
      <Panel title="Configuration">
        <Field label="method">
          <Select value={method} options={methods.filter((m) => m.name !== "hybrid").map((m) => m.name)} onChange={setMethod} />
        </Field>
        {spec && (
          <div className="mt-3">
            <ParamForm spec={spec} value={params} onChange={setParams} />
          </div>
        )}
        <div className="mt-3">
          <Button
            kind="primary"
            disabled={busy}
            onClick={() => start("/experiments/compare", { image_id: image!.id, configs: (["rgb", "ycbcr", "gray"] as const).map((c) => ({ method, params, colour_space: c, label: `${method} · ${c}` })) })}
          >
            {busy ? "running…" : "Run in three colour spaces"}
          </Button>
        </div>
        <ErrorNote error={error ?? job?.error} />
        <div className="mt-2 text-[11px] leading-snug text-ink-3">Gray processing of a colour image is scored against its BT.601 luminance, i.e. against the information the representation was asked to keep.</div>
      </Panel>
      {recs.length ? (
        <Panel title="result" pad={false}>
          <table className="sci">
            <thead>
              <tr>
                <th>colour space</th>
                <th>class</th>
                <th>PSNR</th>
                <th>SSIM</th>
                <th>bytes</th>
                <th>bpp</th>
                <th>stored scalars</th>
                <th>encode</th>
              </tr>
            </thead>
            <tbody>
              {recs.map((r, i) => (
                <tr key={i}>
                  <td>{r.colour_space}</td>
                  <td>
                    <RepBadge rep={r.representation} />
                  </td>
                  <td>{r.psnr_infinite ? "∞" : fmt(r.psnr, 4)}</td>
                  <td>{fmt(r.ssim, 4)}</td>
                  <td>{bytes(r.model_bytes)}</td>
                  <td>{fmt(r.bits_per_pixel, 4)}</td>
                  <td>{r.coefficient_count?.toLocaleString()}</td>
                  <td>{secs(r.encode_seconds)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="grid grid-cols-3 gap-2 p-2">
            {recs.map((r, i) =>
              r.recon_id ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img key={i} src={`/api/reconstructions/${r.recon_id}/png`} alt={r.colour_space} className="w-full border border-rule-2 [image-rendering:pixelated]" />
              ) : null,
            )}
          </div>
        </Panel>
      ) : (
        <Empty>Run the colour-space study.</Empty>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ history
function History() {
  const [exps, setExps] = useState<{ id: string; kind: string; image_id: string; created: number; status: string; request: any }[]>([]);
  const [configs, setConfigs] = useState<{ name: string; config: any }[]>([]);
  useEffect(() => {
    get<{ experiments: typeof exps }>("/experiments").then((r) => setExps(r.experiments));
    get<{ configs: typeof configs }>("/configs").then((r) => setConfigs(r.configs));
  }, []);
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      <Panel title="Stored experiments" pad={false}>
        <div className="max-h-[520px] overflow-auto">
          <table className="sci">
            <thead>
              <tr>
                <th>id</th>
                <th>kind</th>
                <th>image</th>
                <th>created</th>
                <th>export</th>
              </tr>
            </thead>
            <tbody>
              {exps.map((e) => (
                <tr key={e.id}>
                  <td>{e.id}</td>
                  <td>{e.kind}</td>
                  <td>{e.image_id}</td>
                  <td>{new Date(e.created * 1000).toLocaleString()}</td>
                  <td>
                    <a className="text-accent" href={`/api/experiments/${e.id}/export?format=csv`}>
                      csv
                    </a>{" "}
                    ·{" "}
                    <a className="text-accent" href={`/api/experiments/${e.id}/export?format=json`}>
                      json
                    </a>{" "}
                    ·{" "}
                    <button className="text-accent" onClick={() => download(`e2i_${e.kind}_${e.id}_config.json`, e.request)}>
                      config
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <Panel title="Reproducible example configurations (backend/configs)">
        <div className="space-y-3">
          {configs.map((c) => (
            <div key={c.name}>
              <div className="flex items-center justify-between">
                <span className="num text-[12px] text-ink">{c.name}.json</span>
                <Button kind="ghost" onClick={() => download(`${c.name}.json`, c.config)}>
                  download
                </Button>
              </div>
              <div className="text-[11px] text-ink-3">{c.config.description}</div>
              <div className="num text-[10.5px] text-ink-3">
                POST {c.config.endpoint} · {c.config.configs?.length} configs · seed {c.config.seed ?? 0}
              </div>
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
