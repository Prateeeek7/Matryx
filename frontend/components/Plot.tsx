"use client";

// Thin Plotly wrapper: dynamic import (client only), Plotly.react for updates,
// shared scientific theme. Figures are passed straight to Plotly; no copies are
// kept in React state beyond what the caller already holds.

import { useEffect, useRef } from "react";

type AnyObj = Record<string, any>;
let plotlyPromise: Promise<any> | null = null;
const loadPlotly = () => (plotlyPromise ??= import("plotly.js-dist-min").then((m: any) => m.default ?? m));

export const THEME: AnyObj = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "#fbfaf7",
  font: { family: "JetBrains Mono, IBM Plex Mono, ui-monospace, Menlo, monospace", size: 10.5, color: "#474c54" },
  margin: { l: 52, r: 14, t: 22, b: 40 },
  xaxis: { gridcolor: "#e6e3dc", zerolinecolor: "#d8d5cc", linecolor: "#d8d5cc", ticks: "outside", tickcolor: "#d8d5cc" },
  yaxis: { gridcolor: "#e6e3dc", zerolinecolor: "#d8d5cc", linecolor: "#d8d5cc", ticks: "outside", tickcolor: "#d8d5cc" },
  legend: { bgcolor: "rgba(251,250,247,0.85)", bordercolor: "#d8d5cc", borderwidth: 1, font: { size: 10 } },
  hoverlabel: { bgcolor: "#1c1f23", bordercolor: "#1c1f23", font: { color: "#f5f4ef", family: "JetBrains Mono, ui-monospace, monospace", size: 10.5 } },
  colorway: ["#1b6670", "#b0602a", "#4a6fa5", "#6b8e3d", "#8a4f7d", "#3c8d93", "#a3843b", "#5b5f97", "#9c3434"],
};

const isObj = (v: unknown): v is AnyObj => !!v && typeof v === "object" && !Array.isArray(v) && !ArrayBuffer.isView(v);

/** Deep copy of plain-object structure (arrays and typed arrays are shared, not copied). */
function clone(a: AnyObj): AnyObj {
  const out: AnyObj = {};
  for (const k of Object.keys(a)) out[k] = isObj(a[k]) ? clone(a[k]) : a[k];
  return out;
}

/** Recursive merge into a fresh object. Plotly mutates the layout it is given
 *  (axis type, autorange results), so no nested object may be shared with THEME
 *  or with the caller's memoised layout. */
function merge(a: AnyObj, b: AnyObj): AnyObj {
  const out = clone(a);
  for (const k of Object.keys(b)) out[k] = isObj(b[k]) ? (isObj(out[k]) ? merge(out[k], b[k]) : clone(b[k])) : b[k];
  return out;
}

export const SEQ = [
  [0, "#f5f4ef"], [0.25, "#b9d6d2"], [0.5, "#5c9e9b"], [0.75, "#1b6670"], [1, "#16262b"],
];
export const DIVERGING = [
  [0, "#2f5f8a"], [0.5, "#f5f4ef"], [1, "#9c3434"],
];

export default function Plot({
  data,
  layout = {},
  config = {},
  height = 320,
  onClick,
  onHover,
  className = "",
}: {
  data: AnyObj[];
  layout?: AnyObj;
  config?: AnyObj;
  height?: number;
  onClick?: (ev: any) => void;
  onHover?: (ev: any) => void;
  className?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const handlers = useRef({ onClick, onHover });
  handlers.current = { onClick, onHover };

  useEffect(() => {
    let alive = true;
    loadPlotly().then((Plotly) => {
      if (!alive || !ref.current) return;
      const el: any = ref.current;
      const first = !el._fullLayout;
      // touch screens: swipes must scroll the page, not pan/zoom the chart (taps still show values)
      const touch = window.matchMedia("(pointer: coarse)").matches;
      const touchLayout = touch ? { dragmode: false } : {};
      Plotly.react(el, data, merge(merge(merge(THEME, { height, autosize: true }), layout), touchLayout), {
        displaylogo: false,
        responsive: true,
        // never offer to upload figure data to an external charting service
        showSendToCloud: false,
        showEditInChartStudio: false,
        modeBarButtonsToRemove: ["lasso2d", "select2d", "toggleSpikelines", "sendChartToCloud"],
        toImageButtonOptions: { format: "svg", scale: 1 },
        ...config,
        ...(touch ? { scrollZoom: false } : {}),
      });
      if (first) {
        el.on("plotly_click", (e: any) => handlers.current.onClick?.(e));
        el.on("plotly_hover", (e: any) => handlers.current.onHover?.(e));
      }
    });
    return () => {
      alive = false;
    };
  }, [data, layout, config, height]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) loadPlotly().then((P) => P.purge(el));
    };
  }, []);

  return <div ref={ref} className={`w-full ${className}`} style={{ minHeight: height }} />;
}
