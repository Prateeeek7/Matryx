"use client";

import type { MethodSpec, ParamSpec } from "@/lib/api";
import { fmt } from "@/lib/format";
import { useLab } from "@/lib/state";
import { Field, Select, inputCls } from "./ui";

export function defaults(spec: MethodSpec | undefined): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  spec?.params.forEach((p) => (out[p.name] = structuredClone(p.default)));
  return out;
}

const LINEAR_RESIDUAL = ["fourier", "wavelet", "dct", "svd", "pca", "sparse_dictionary"];

function NumberParam({ p, value, onChange }: { p: ParamSpec; value: number; onChange: (v: number) => void }) {
  const lo = p.min ?? 0;
  const hi = p.max ?? 1;
  const isInt = p.type === "int";
  const useLog = p.log && lo > 0;
  const span = isInt ? Math.min(hi, Math.max(lo + 1, lo * 1 + 512)) : hi;
  const toSlider = (v: number) => (useLog ? (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo)) : (v - lo) / ((isInt ? span : hi) - lo));
  const fromSlider = (t: number) => {
    const v = useLog ? Math.exp(Math.log(lo) + t * (Math.log(hi) - Math.log(lo))) : lo + t * ((isInt ? span : hi) - lo);
    return isInt ? Math.round(v) : Number(v.toPrecision(4));
  };
  return (
    <div className="flex items-center gap-2">
      <input type="range" min={0} max={1} step={0.001} value={Math.min(1, Math.max(0, toSlider(value)))} onChange={(e) => onChange(fromSlider(Number(e.target.value)))} className="min-w-0 flex-1" />
      <input
        className={`${inputCls} !w-[86px] text-right`}
        value={String(value)}
        onChange={(e) => {
          const v = Number(e.target.value);
          if (!Number.isNaN(v)) onChange(isInt ? Math.round(v) : v);
        }}
      />
    </div>
  );
}

export default function ParamForm({ spec, value, onChange, exclude = [] }: { spec: MethodSpec; value: Record<string, unknown>; onChange: (v: Record<string, unknown>) => void; exclude?: string[] }) {
  const { methods } = useLab();
  const set = (k: string, v: unknown) => onChange({ ...value, [k]: v });
  return (
    <div className="grid grid-cols-1 gap-x-4 gap-y-2.5 md:grid-cols-2">
      {spec.params
        .filter((p) => !exclude.includes(p.name))
        .map((p) => {
          const v = value[p.name] ?? p.default;
          const hint = `${p.description}${p.min !== undefined ? ` [${fmt(p.min)}, ${fmt(p.max)}]` : ""}`;
          if (p.type === "object") {
            const sub = (v as { method: string; params: Record<string, unknown> }) ?? { method: "svd", params: {} };
            const allowed = p.name === "residual" ? methods.filter((m) => LINEAR_RESIDUAL.includes(m.name)) : methods.filter((m) => m.name !== "hybrid" && m.name !== "raw");
            const subSpec = methods.find((m) => m.name === sub.method);
            return (
              <div key={p.name} className="col-span-full border border-rule-2 bg-paper p-2">
                <Field label={`${p.name} — method`} hint={hint}>
                  <Select value={sub.method} options={allowed.map((m) => m.name)} onChange={(m) => set(p.name, { method: m, params: defaults(methods.find((x) => x.name === m)) })} />
                </Field>
                {subSpec && (
                  <div className="mt-2">
                    <ParamForm spec={subSpec} value={{ ...defaults(subSpec), ...sub.params }} onChange={(np) => set(p.name, { method: sub.method, params: np })} />
                  </div>
                )}
              </div>
            );
          }
          return (
            <Field key={p.name} label={p.name} hint={hint}>
              {p.type === "choice" ? (
                <Select value={v as string | number} options={p.options as (string | number)[]} onChange={(x) => set(p.name, x)} />
              ) : p.type === "bool" ? (
                <div className="flex h-[24px] items-center">
                  <input type="checkbox" checked={Boolean(v)} onChange={(e) => set(p.name, e.target.checked)} className="accent-[var(--color-accent)]" />
                  <span className="ml-2 text-[11px] text-ink-3">{String(Boolean(v))}</span>
                </div>
              ) : (
                <NumberParam p={p} value={Number(v)} onChange={(x) => set(p.name, x)} />
              )}
              <div className="mt-0.5 line-clamp-2 text-[10.5px] leading-snug text-ink-3">{p.description}</div>
            </Field>
          );
        })}
    </div>
  );
}
