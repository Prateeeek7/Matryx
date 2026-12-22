"use client";

import { useEffect, useState } from "react";
import { ModelHeader, ModelPicker } from "@/components/figures";
import { EquationBlock, type Eq } from "@/components/equation";
import { InlineTex } from "@/components/Tex";
import { Button, ErrorNote, PageHeader, Panel, Select, useAsync } from "@/components/ui";
import { get, postForm, type ModelSummary } from "@/lib/api";
import { fmt } from "@/lib/format";
import { useLab } from "@/lib/state";


const LEVELS = [
  { n: 3, label: "leading terms" },
  { n: 8, label: "structured" },
  { n: 20, label: "detailed" },
  { n: 60, label: "extended" },
];

export default function Equations() {
  const { modelId, setModelId, bump } = useLab();
  const [model, setModel] = useState<ModelSummary | null>(null);
  const [eq, setEq] = useState<Eq | null>(null);
  const [n, setN] = useState(8);
  const [ch, setCh] = useState(0);
  const { error, run } = useAsync();

  useEffect(() => {
    if (!modelId) return;
    get<ModelSummary>(`/models/${modelId}`).then(setModel).catch(() => setModel(null));
  }, [modelId]);
  useEffect(() => {
    if (!modelId) return;
    get<Eq>(`/models/${modelId}/equation?n_terms=${n}&channel=${ch}`).then(setEq).catch(() => setEq(null));
  }, [modelId, n, ch]);

  const importFile = (f: File) =>
    run(async () => {
      const fd = new FormData();
      fd.append("file", f);
      const m = await postForm<ModelSummary>("/models/import", fd);
      setModelId(m.id);
      bump();
    });

  return (
    <div>
      <PageHeader index="3" title="Equation Explorer">
        The model rendered as mathematics at increasing levels of detail: the closed form of the family, the symbols with this model&apos;s values, and the expression instantiated with its most significant terms.
        The remainder term <InlineTex tex={String.raw`\mathcal R_n`} /> counts stored terms omitted from the display, never from the model; every coefficient is listed in the table below.
      </PageHeader>
      <div className="space-y-4 p-3 sm:p-6">
        <Panel title="Model">
          <div className="grid grid-cols-1 items-end gap-3 lg:grid-cols-[minmax(0,1fr)_auto_110px]">
            <ModelPicker value={modelId} onChange={setModelId} />
            <div className="flex gap-1 whitespace-nowrap">
              {LEVELS.map((l) => (
                <Button key={l.n} kind={l.n === n ? "primary" : "default"} onClick={() => setN(l.n)} title={`${l.n} terms`}>
                  {l.label}
                </Button>
              ))}
            </div>
            {model && model.method !== "hybrid" && model.shape[2] > 1 ? <Select value={ch} options={Array.from({ length: model.shape[2] }, (_, i) => i)} labels={Object.fromEntries(Array.from({ length: model.shape[2] }, (_, i) => [i, `channel ${i}`]))} onChange={setCh} /> : <span />}
          </div>
          {model && (
            <div className="mt-3">
              <ModelHeader m={model} />
            </div>
          )}
        </Panel>
        {eq && <EquationBlock eq={eq} />}
        {eq?.children &&
          Object.entries(eq.children).map(([k, c]) => (
            <div key={k}>
              <div className="label mb-1.5">{k} component</div>
              <EquationBlock eq={c} />
            </div>
          ))}
        {model && <CoefficientTable model={model} />}
        <Panel title="Export and reproducibility">
          {model && (
            <div className="flex flex-wrap items-center gap-2">
              {(
                [
                  ["npz", "NumPy archive (.e2i.npz)"],
                  ["json", "JSON model"],
                  ["csv", "CSV coefficients"],
                  ["tex", "LaTeX document"],
                ] as const
              ).map(([f, l]) => (
                <a key={f} href={`/api/models/${model.id}/export?format=${f}`}>
                  <Button>{l}</Button>
                </a>
              ))}
              <label className="ml-4 cursor-pointer border border-dashed border-rule px-2.5 py-1 text-[12px] text-ink-2 hover:border-accent">
                import model (.npz / .json)
                <input type="file" accept=".npz,.json" className="hidden" onChange={(e) => e.target.files?.[0] && importFile(e.target.files[0])} />
              </label>
            </div>
          )}
          <pre className="num mt-3 overflow-auto border border-rule-2 bg-paper p-2 text-[10.5px] leading-relaxed text-ink-2">{`# reproduce the reconstruction outside the application (backend/ on PYTHONPATH)
python -m e2i.reconstruct.engine e2i_${model?.method ?? "method"}_${model?.id ?? "id"}.e2i.npz out.png

# or in Python
import numpy as np
from e2i.core.model import MathModel
from e2i.reconstruct.engine import reconstruct
m = MathModel.from_bytes(open("model.e2i.npz", "rb").read())   # or e2i.export.model_from_json(text)
image, info = reconstruct(m)                                   # (H, W, C) float in [0, 1]
np.load("model.e2i.npz")["__header__"].tobytes()              # JSON header: basis, params, quantisation`}</pre>
          <ErrorNote error={error} />
        </Panel>
      </div>
    </div>
  );
}


function CoefficientTable({ model }: { model: ModelSummary }) {
  const [page, setPage] = useState(0);
  const [sort, setSort] = useState<"magnitude" | "index">("magnitude");
  const [data, setData] = useState<{ columns: string[]; rows: number[][]; total: number } | null>(null);
  const limit = 50;
  useEffect(() => setPage(0), [model.id, sort]);
  useEffect(() => {
    get<typeof data>(`/models/${model.id}/coefficients?offset=${page * limit}&limit=${limit}&sort=${sort}`).then(setData).catch(() => setData(null));
  }, [model.id, page, sort]);
  if (!data) return null;
  const pages = Math.max(1, Math.ceil(data.total / limit));
  return (
    <Panel
      title={`Coefficient table — ${data.total.toLocaleString()} rows`}
      right={
        <>
          <div className="w-32">
            <Select value={sort} options={["magnitude", "index"] as const} labels={{ magnitude: "by magnitude", index: "storage order" }} onChange={setSort} />
          </div>
          <Button onClick={() => setPage((p) => Math.max(0, p - 1))} disabled={page === 0}>
            ‹
          </Button>
          <span className="num text-[11px] text-ink-3">
            {page + 1} / {pages}
          </span>
          <Button onClick={() => setPage((p) => Math.min(pages - 1, p + 1))} disabled={page >= pages - 1}>
            ›
          </Button>
        </>
      }
      pad={false}
    >
      <div className="max-h-[420px] overflow-auto">
        <table className="sci">
          <thead>
            <tr>
              <th>#</th>
              {data.columns.map((c) => (
                <th key={c}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.rows.map((r, i) => (
              <tr key={i}>
                <td>{page * limit + i + 1}</td>
                {r.map((v, j) => (
                  <td key={j}>{Number.isInteger(v) && Math.abs(v) < 1e7 ? v : fmt(v, 6)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
