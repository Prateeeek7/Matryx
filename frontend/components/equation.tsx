"use client";

import Tex, { InlineTex } from "@/components/Tex";
import { Panel } from "@/components/ui";
import { fmt } from "@/lib/format";

/** LaTeX description of a model at one level of detail (from GET /models/{id}/equation). */
export type Eq = {
  method: string;
  general: string;
  transform?: string;
  instantiated: string;
  colour_transform?: string | null;
  symbols: { name: string; latex: string; value: unknown; meaning: string }[];
  children?: Record<string, Eq>;
};

export function EquationBlock({ eq }: { eq: Eq }) {
  return (
    <div className="grid grid-cols-1 gap-4 2xl:grid-cols-[1.4fr_1fr]">
      <Panel title="Representation">
        <div className="label mb-0.5">general form</div>
        <Tex tex={eq.general} />
        {eq.transform && (
          <>
            <div className="label mt-2 mb-0.5">definitions</div>
            <Tex tex={eq.transform} />
          </>
        )}
        {eq.colour_transform && (
          <>
            <div className="label mt-2 mb-0.5">working colour space</div>
            <Tex tex={eq.colour_transform} />
          </>
        )}
        <div className="label mt-3 mb-0.5">instantiated</div>
        <div className="border border-rule-2 bg-paper px-2">
          <Tex tex={eq.instantiated} />
        </div>
      </Panel>
      {eq.symbols.length > 0 && (
        <Panel title="Symbols" pad={false}>
          <table className="sci">
            <thead>
              <tr>
                <th>symbol</th>
                <th>value</th>
                <th style={{ textAlign: "left" }}>meaning</th>
              </tr>
            </thead>
            <tbody>
              {eq.symbols.map((s) => (
                <tr key={s.name}>
                  <td>
                    <InlineTex tex={s.latex} />
                  </td>
                  <td>{Array.isArray(s.value) ? s.value.map((v) => (typeof v === "number" ? fmt(v) : String(v))).join(", ") : typeof s.value === "number" ? fmt(s.value, 6) : String(s.value ?? "—")}</td>
                  <td style={{ textAlign: "left", fontFamily: "var(--font-sans)", whiteSpace: "normal" }}>{s.meaning}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}
    </div>
  );
}
