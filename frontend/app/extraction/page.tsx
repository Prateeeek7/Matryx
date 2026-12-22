"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { CoefficientGrid, CoefficientHistogram, CurveViews, DctViews, FourierViews, PcaViews, SpatialOverlay, SvdViews, WaveletViews } from "@/components/analysis";
import { describeParams, ModelHeader, useModels } from "@/components/figures";
import ParamForm, { defaults } from "@/components/ParamForm";
import { Button, Empty, ErrorNote, Field, KV, NoImage, PageHeader, Panel, RepBadge, Select, StatusBadge, useAsync } from "@/components/ui";
import { get, post, type ImageMeta, type ModelSummary } from "@/lib/api";
import { bytes, fmt, secs } from "@/lib/format";
import { useLab } from "@/lib/state";

export default function Extraction() {
  const { image, methods, modelId, setModelId, bump } = useLab();
  const [method, setMethod] = useState("wavelet");
  const spec = methods.find((m) => m.name === method);
  const [params, setParams] = useState<Record<string, unknown>>({});
  const [cs, setCs] = useState<"rgb" | "gray" | "ycbcr">("rgb");
  const [seed, setSeed] = useState(0);
  const [model, setModel] = useState<ModelSummary | null>(null);
  const models = useModels(image?.id);
  const { busy, error, run } = useAsync();

  useEffect(() => setParams(defaults(spec)), [spec]);
  useEffect(() => {
    if (modelId && (!model || model.id !== modelId)) get<ModelSummary>(`/models/${modelId}`).then((m) => (m.image_id === image?.id ? setModel(m) : setModel(null))).catch(() => {});
  }, [modelId, image?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const families = useMemo(() => {
    const order = ["frequency", "multiresolution", "low-rank", "statistical", "functional", "geometric", "sparse", "hybrid", "baseline"];
    return [...methods].sort((a, b) => order.indexOf(a.family) - order.indexOf(b.family));
  }, [methods]);

  if (!image) return <NoImage />;
  const extract = () =>
    run(async () => {
      const m = await post<ModelSummary>("/models", { image_id: image.id, method, params, colour_space: cs, seed });
      setModel(m);
      setModelId(m.id);
      bump();
    });

  return (
    <div>
      <PageHeader index="2" title="Mathematical Extraction">
        Choose a basis, its parameters and the working colour space; the encoder computes the transform, selects coefficients and writes a model archive. Full transforms are cached per image, so changing only the
        retention budget re-runs selection and storage on a cached intermediate — this is reported per model.
      </PageHeader>
      <div className="grid grid-cols-1 gap-4 p-3 sm:p-6 xl:grid-cols-[380px_1fr]">
        <div className="space-y-4">
          <Panel title="Method">
            <div className="max-h-[260px] overflow-auto border border-rule-2">
              <table className="sci">
                <tbody>
                  {families.map((m) => (
                    <tr key={m.name} className={`cursor-pointer ${m.name === method ? "sel" : ""}`} onClick={() => setMethod(m.name)}>
                      <td>
                        <span className="text-ink">{m.title}</span>
                        <div className="text-[10px] text-ink-3">{m.family}</div>
                      </td>
                      <td>{m.status === "research_preview" ? <StatusBadge status={m.status} /> : null}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {spec && <div className="mt-2 text-[11.5px] leading-snug text-ink-2">{spec.summary}</div>}
          </Panel>
          {spec && (
            <Panel title="Parameters" right={<Button kind="ghost" onClick={() => setParams(defaults(spec))}>reset</Button>}>
              <div className="mb-3 grid grid-cols-2 gap-3">
                <Field label="colour space">
                  <Select value={cs} options={["rgb", "ycbcr", "gray"] as const} onChange={setCs} />
                </Field>
                <Field label="random seed">
                  <input className="w-full border border-rule bg-paper px-1.5 py-[3px] num text-[11.5px]" value={seed} onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))} />
                </Field>
              </div>
              <ParamForm spec={spec} value={params} onChange={setParams} />
              <div className="mt-3 flex items-center gap-2">
                <Button kind="primary" onClick={extract} disabled={busy}>
                  {busy ? "computing…" : "Extract representation"}
                </Button>
                <span className="num text-[10.5px] text-ink-3">POST /api/models</span>
              </div>
              <div className="mt-2">
                <ErrorNote error={error} />
              </div>
            </Panel>
          )}
          <Panel title={`Models of ${image.name}`} pad={false}>
            <div className="max-h-[300px] overflow-auto">
              <table className="sci">
                <tbody>
                  {models.map((m) => (
                    <tr key={m.id} className={`cursor-pointer ${model?.id === m.id ? "sel" : ""}`} onClick={() => (setModel(m), setModelId(m.id))}>
                      <td>
                        {m.method} <span className="text-ink-3">{describeParams(m)}</span>
                      </td>
                      <td>{bytes(m.rate.model_bytes)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
        <div className="min-w-0 space-y-4">{model ? <ModelDetail image={image} model={model} /> : <Empty>Extract a representation to inspect its coefficients.</Empty>}</div>
      </div>
    </div>
  );
}

function ModelDetail({ image, model }: { image: ImageMeta; model: ModelSummary }) {
  const r = model.rate;
  const cache = (model.meta.cache ?? []) as { intermediate: string; hit: boolean }[];
  return (
    <>
      <Panel title="Model archive" right={<span className="num text-[11px] text-ink-3">{model.id}.e2i.npz</span>}>
        <ModelHeader m={model} />
        <div className="mt-3 grid grid-cols-1 gap-4 lg:grid-cols-3">
          <KV
            rows={[
              ["archive bytes (measured)", r.model_bytes.toLocaleString()],
              ["8-bit raster bytes", r.raw_bytes_8bit.toLocaleString()],
              ["compression ratio", fmt(r.compression_ratio, 4) + " : 1"],
              ["bits per pixel", fmt(r.bits_per_pixel, 4)],
            ]}
          />
          <KV
            rows={[
              ["stored scalars", r.coefficient_count.toLocaleString()],
              ["retained (of H·W·C)", fmt(r.retained_coefficient_pct, 4) + " %"],
              ["energy retained", model.meta.energy_retained != null ? fmt(model.meta.energy_retained, 6) : "—"],
              ["encode time", secs(model.meta.encode_seconds)],
            ]}
          />
          <KV
            rows={[
              ["representation", <RepBadge key="r" rep={model.representation} />],
              ["verification max |error|", model.meta.verification_max_abs_error != null ? fmt(model.meta.verification_max_abs_error) : "not applicable"],
              ["seed", String(model.meta.seed ?? 0)],
              ["cache", cache.length ? cache.map((c) => `${c.intermediate}:${c.hit ? "hit" : "computed"}`).join(", ") : "none used"],
            ]}
          />
        </div>
        <div className="label mt-3 mb-1">stored arrays</div>
        <table className="sci">
          <thead>
            <tr>
              <th>array</th>
              <th>dtype</th>
              <th>shape</th>
              <th>encoding</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(model.arrays).map(([k, a]) => (
              <tr key={k}>
                <td>{k}</td>
                <td>{a.dtype}</td>
                <td>{a.shape.join("×") || "scalar"}</td>
                <td>{a.encoding}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="mt-3 flex gap-2">
          <Link href="/equations">
            <Button>Open in Equation Explorer →</Button>
          </Link>
          <Link href="/reconstruction">
            <Button>Reconstruct independently →</Button>
          </Link>
        </div>
      </Panel>
      <MethodViews image={image} model={model} />
      <CoefficientHistogram hist={model.value_histogram} title={`distribution of stored values, log10 |v| (${model.value_histogram?.n?.toLocaleString() ?? "—"} non-zero values in the archive)`} />
    </>
  );
}

function MethodViews({ image, model }: { image: ImageMeta; model: ModelSummary }) {
  switch (model.method) {
    case "fourier":
      return <FourierViews image={image} model={model} />;
    case "wavelet":
      return <WaveletViews image={image} model={model} />;
    case "svd":
      return <SvdViews image={image} model={model} />;
    case "curves":
      return <CurveViews image={image} model={model} />;
    case "dct":
      return <DctViews model={model} />;
    case "pca":
      return <PcaViews model={model} />;
    case "piecewise":
    case "interpolation":
    case "gmm":
      return <SpatialOverlay image={image} model={model} />;
    case "rbf":
    case "polynomial":
      return <CoefficientGrid model={model} />;
    default:
      return (
        <div className="space-y-4">
          {Object.keys(model.children).length > 0 && (
            <Panel title="components (each decoded independently, then summed)">
              <table className="sci">
                <thead>
                  <tr>
                    <th>component</th>
                    <th>method</th>
                    <th>class</th>
                    <th>parameters</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(model.children).map(([k, c]) => (
                    <tr key={k}>
                      <td>{k}</td>
                      <td>{c.method}</td>
                      <td>
                        <RepBadge rep={c.representation} />
                      </td>
                      <td className="text-ink-3">{describeParams({ method: c.method, params: c.params })}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          )}
          <Panel title="model metadata">
            <pre className="num max-h-[360px] overflow-auto text-[10.5px] text-ink-2">{JSON.stringify(model.meta, null, 1)}</pre>
          </Panel>
        </div>
      );
  }
}
