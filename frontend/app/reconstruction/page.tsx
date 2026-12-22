"use client";

import { useEffect, useMemo, useState } from "react";
import { Heatmap, ImagePlot, ModelHeader, ModelPicker } from "@/components/figures";
import Plot from "@/components/Plot";
import { Button, Empty, ErrorNote, KV, PageHeader, Panel, RepBadge, useAsync } from "@/components/ui";
import { decode2D, get, imageUrl, post, reconUrl, type B64Array, type ModelSummary, type Recon } from "@/lib/api";
import { bytes, fmt, psnr, REPRESENTATION_TEXT, secs } from "@/lib/format";
import { useLab } from "@/lib/state";

// progressive options the decoders accept, per method
const PROGRESSIVE: Record<string, { key: string; label: string; max: (m: ModelSummary) => number }> = {
  fourier: { key: "top_n", label: "use the n largest stored terms", max: (m) => m.rate.coefficient_count / 2 },
  dct: { key: "top_n", label: "use the n largest stored coefficients", max: (m) => m.rate.coefficient_count },
  wavelet: { key: "levels", label: "detail levels included (coarse → fine)", max: (m) => Number((m.params as any).effective_level) },
  svd: { key: "rank", label: "rank used", max: (m) => Math.max(...((m.meta.ranks as number[]) ?? [1])) },
  pca: { key: "components", label: "components used", max: (m) => Number((m.params as any).components_effective) },
  polynomial: { key: "degree", label: "maximum degree used", max: (m) => Number((m.params as any).degree_x_effective) },
};

export default function Reconstruction() {
  const { modelId, setModelId, image } = useLab();
  const [model, setModel] = useState<ModelSummary | null>(null);
  const [recon, setRecon] = useState<Recon | null>(null);
  const [opt, setOpt] = useState<number | null>(null);
  const [err, setErr] = useState<{ abs: number[][]; signed: number[][]; max: number } | null>(null);
  const [spec, setSpec] = useState<{ orig: any; rec: any } | null>(null);
  const { busy, error, run } = useAsync();

  useEffect(() => {
    setRecon(null);
    setErr(null);
    setSpec(null);
    setOpt(null);
    if (modelId) get<ModelSummary>(`/models/${modelId}`).then(setModel).catch(() => setModel(null));
  }, [modelId]);

  const prog = model ? PROGRESSIVE[model.method] : undefined;
  const go = (value: number | null) =>
    run(async () => {
      if (!model) return;
      const options = prog && value !== null ? { [prog.key]: value } : {};
      const r = await post<Recon>("/reconstructions", { model_id: model.id, options });
      setRecon(r);
      if (r.quality) {
        const [a, s] = await Promise.all([get<{ map: B64Array; max: number }>(`/reconstructions/${r.id}/error?kind=abs`), get<{ map: B64Array }>(`/reconstructions/${r.id}/error?kind=signed`)]);
        setErr({ abs: decode2D(a.map), signed: decode2D(s.map), max: a.max });
      } else setErr(null);
      const [rs, os] = await Promise.all([
        get<any>(`/reconstructions/${r.id}/spectrum`),
        model.image_id ? get<any>(`/images/${model.image_id}/analysis/spectrum?colour_space=${model.colour_space === "gray" ? "gray" : "rgb"}`) : Promise.resolve(null),
      ]);
      setSpec({ orig: os, rec: rs });
    });

  const radial = useMemo(() => {
    if (!spec) return [];
    const out: any[] = [{ type: "scatter", mode: "lines", x: spec.rec.radial_frequency, y: spec.rec.radial_power, name: "reconstruction", line: { color: "#b0602a", width: 1.5 } }];
    if (spec.orig) out.unshift({ type: "scatter", mode: "lines", x: spec.orig.radial_frequency, y: spec.orig.radial_power, name: "original", line: { color: "#1b6670", width: 1.5 } });
    return out;
  }, [spec]);

  const [h, w] = model?.shape ?? [0, 0];
  return (
    <div>
      <PageHeader index="4" title="Reconstruction Lab">
        The reconstruction engine is given one input: the model archive. It regenerates bases, dictionaries and measurement matrices from the stored parameters, decodes in the working colour space and converts
        to display RGB. Scoring against the original is a separate step that runs afterwards.
      </PageHeader>
      <div className="space-y-4 p-3 sm:p-6">
        <Panel title="Model">
          <ModelPicker value={modelId} onChange={setModelId} />
          {model && (
            <div className="mt-3 space-y-3">
              <ModelHeader m={model} />
              <div className="text-[11.5px] text-ink-3">{REPRESENTATION_TEXT[model.representation]?.text}</div>
              <div className="flex flex-wrap items-center gap-3">
                <Button kind="primary" onClick={() => go(null)} disabled={busy}>
                  {busy ? "decoding…" : "Reconstruct from archive"}
                </Button>
                {prog && (
                  <div className="flex items-center gap-2 border-l border-rule pl-3">
                    <span className="num text-[11px] text-ink-2">{prog.label}</span>
                    <input type="range" min={prog.key === "levels" ? 0 : 1} max={Math.max(1, Math.floor(prog.max(model)))} step={1} value={opt ?? Math.floor(prog.max(model))} onChange={(e) => setOpt(Number(e.target.value))} className="w-48" />
                    <span className="num w-14 text-[11px]">{opt ?? Math.floor(prog.max(model))}</span>
                    <Button onClick={() => go(opt ?? Math.floor(prog.max(model)))} disabled={busy}>
                      partial reconstruction
                    </Button>
                  </div>
                )}
              </div>
              <ErrorNote error={error} />
            </div>
          )}
        </Panel>
        {!recon ? (
          <Empty>Run a reconstruction to see the decoded image, its error maps and metrics.</Empty>
        ) : (
          <>
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-2 2xl:grid-cols-4">
              <Panel title="original (reference)">{model?.image_id ? <ImagePlot src={imageUrl(model.image_id, model.colour_space === "gray" ? "gray" : "rgb")} w={w} h={h} height={280} /> : <Empty>imported model — no original available</Empty>}</Panel>
              <Panel title="reconstruction (from archive)">
                <ImagePlot src={reconUrl(recon.id)} w={w} h={h} height={280} />
              </Panel>
              <Panel title={`absolute error, channel mean |I − Î| (map max ${err ? fmt(err.max, 3) : "—"})`}>{err ? <Heatmap z={err.abs} height={280} colorbarTitle="|e|" /> : <Empty>no reference</Empty>}</Panel>
              <Panel title="signed difference heatmap, channel mean Î − I">{err ? <Heatmap z={err.signed} height={280} signed colorbarTitle="e" /> : <Empty>no reference</Empty>}</Panel>
            </div>
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
              <Panel title="quality">
                {recon.quality ? (
                  <KV
                    rows={[
                      ["MSE", fmt(recon.quality.mse, 5)],
                      ["RMSE", fmt(recon.quality.rmse, 5)],
                      ["PSNR", psnr(recon.quality)],
                      ["SSIM", fmt(recon.quality.ssim, 5)],
                      ["MAE", fmt(recon.quality.mae, 5)],
                      ["max |error|", fmt(recon.quality.max_abs_error, 4)],
                    ]}
                  />
                ) : (
                  <div className="text-[12px] text-ink-3">{recon.evaluation ?? "not evaluated"}</div>
                )}
                <div className="mt-2 text-[10.5px] text-ink-3">Both images rounded to 8 bits before scoring. SSIM: 11×11 Gaussian window, σ = 1.5.</div>
              </Panel>
              <Panel title="rate and decoding">
                <KV
                  rows={[
                    ["archive bytes", bytes(model?.rate.model_bytes)],
                    ["compression ratio", `${fmt(model?.rate.compression_ratio, 4)} : 1`],
                    ["bits per pixel", fmt(model?.rate.bits_per_pixel, 4)],
                    ["retained coefficients", `${fmt(model?.rate.retained_coefficient_pct, 4)} %`],
                    ["decode time", secs(recon.decode.decode_seconds)],
                    ["out-of-range before clip", `${fmt((recon.decode.fraction_out_of_range_before_clip ?? 0) * 100, 3)} %`],
                    ["decoder options", JSON.stringify(recon.decode.options ?? {})],
                    ["decoder inputs", (recon.inputs ?? []).join(", ")],
                  ]}
                />
              </Panel>
              <Panel title="radial power spectrum">
                <Plot data={radial} layout={{ yaxis: { type: "log" }, xaxis: { title: { text: "cycles / px" } }, margin: { t: 8 }, legend: { x: 0.98, xanchor: "right", y: 0.98 } }} height={240} />
              </Panel>
            </div>
            <div className="text-[11px] text-ink-3">
              Classification: <RepBadge rep={model?.representation} /> · reconstruction id <span className="num">{recon.id}</span>
              {!image || model?.image_id !== image.id ? " · note: this model belongs to a different working image" : ""}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
