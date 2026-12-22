"use client";

import Link from "next/link";
import { useState } from "react";
import { REPRESENTATION_TEXT } from "@/lib/format";

export function PageHeader({ index, title, children }: { index: string; title: string; children?: React.ReactNode }) {
  return (
    <header className="border-b border-rule px-4 pt-4 pb-3 sm:px-6 sm:pt-5 sm:pb-4">
      <div className="label">§{index}</div>
      <h1 className="mt-1 text-[19px] font-semibold tracking-tight text-ink">{title}</h1>
      {children && <div className="mt-1.5 max-w-[920px] text-[12.5px] leading-relaxed text-ink-2">{children}</div>}
    </header>
  );
}

export function Panel({ title, right, children, className = "", pad = true }: { title?: React.ReactNode; right?: React.ReactNode; children: React.ReactNode; className?: string; pad?: boolean }) {
  return (
    <section className={`border border-rule bg-panel ${className}`}>
      {title !== undefined && (
        <div className="flex items-center justify-between gap-3 border-b border-rule px-3 py-1.5">
          <div className="label !text-ink-2">{title}</div>
          {right && <div className="flex items-center gap-2">{right}</div>}
        </div>
      )}
      <div className={pad ? "p-3" : ""}>{children}</div>
    </section>
  );
}

export function Button({ children, onClick, disabled, kind = "default", type = "button", title }: { children: React.ReactNode; onClick?: () => void; disabled?: boolean; kind?: "default" | "primary" | "ghost"; type?: "button" | "submit"; title?: string }) {
  const base = "inline-flex items-center gap-1.5 px-2.5 py-1 text-[12px] border transition-colors disabled:opacity-40 disabled:cursor-not-allowed";
  const k = {
    default: "border-rule bg-panel hover:bg-sunk text-ink",
    primary: "border-accent bg-accent text-paper hover:bg-[#15545c]",
    ghost: "border-transparent text-accent hover:bg-accent-soft",
  }[kind];
  return (
    <button type={type} title={title} className={`${base} ${k}`} onClick={onClick} disabled={disabled}>
      {children}
    </button>
  );
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block" title={hint}>
      <div className="mb-0.5 flex items-baseline justify-between gap-2">
        <span className="num text-[11px] text-ink-2">{label}</span>
      </div>
      {children}
    </label>
  );
}

export const inputCls = "w-full border border-rule bg-paper px-1.5 py-[3px] num text-[11.5px] text-ink outline-none focus:border-accent";

export function Select<T extends string | number>({ value, options, onChange, labels }: { value: T; options: T[]; onChange: (v: T) => void; labels?: Record<string, string> }) {
  return (
    <select className={inputCls} value={String(value)} onChange={(e) => onChange(options.find((o) => String(o) === e.target.value) as T)}>
      {options.map((o) => (
        <option key={String(o)} value={String(o)}>
          {labels?.[String(o)] ?? String(o)}
        </option>
      ))}
    </select>
  );
}

export function Badge({ children, tone = "neutral" }: { children: React.ReactNode; tone?: "neutral" | "accent" | "warn" | "err" }) {
  const t = {
    neutral: "border-rule text-ink-2 bg-paper",
    accent: "border-accent/40 text-accent bg-accent-soft",
    warn: "border-warn/40 text-warn bg-[#f3e9dc]",
    err: "border-err/40 text-err bg-[#f2dede]",
  }[tone];
  return <span className={`inline-block border px-1.5 py-[1px] num text-[10px] uppercase tracking-wide ${t}`}>{children}</span>;
}

export function StatusBadge({ status }: { status?: string }) {
  if (status === "research_preview") return <Badge tone="warn">research preview</Badge>;
  return <Badge tone="accent">implemented</Badge>;
}

export function RepBadge({ rep }: { rep?: string }) {
  if (!rep) return null;
  const tone = rep === "exact_numerical" || rep === "lossless_storage" ? "accent" : rep === "geometric_approximation" ? "warn" : "neutral";
  return (
    <span title={REPRESENTATION_TEXT[rep]?.text}>
      <Badge tone={tone}>{REPRESENTATION_TEXT[rep]?.short ?? rep}</Badge>
    </span>
  );
}

export function KV({ rows }: { rows: [string, React.ReactNode][] }) {
  return (
    <table className="w-full">
      <tbody>
        {rows.map(([k, v]) => (
          <tr key={k} className="border-b border-rule-2 last:border-0">
            <td className="py-[3px] pr-3 align-top text-[11.5px] text-ink-3">{k}</td>
            <td className="num py-[3px] text-right text-[11.5px] text-ink">{v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function ErrorNote({ error }: { error: string | null | undefined }) {
  if (!error) return null;
  return <div className="border border-err/40 bg-[#f6e6e4] px-2.5 py-1.5 num text-[11.5px] text-err">{error}</div>;
}

export function Progress({ value, label }: { value: number; label?: string }) {
  return (
    <div className="flex items-center gap-3">
      <div className="h-[5px] flex-1 bg-sunk">
        <div className="h-full bg-accent transition-[width]" style={{ width: `${Math.round(value * 100)}%` }} />
      </div>
      <span className="num w-44 truncate text-[11px] text-ink-3">{label ?? `${Math.round(value * 100)}%`}</span>
    </div>
  );
}

export function Tabs({ tabs, value, onChange }: { tabs: { key: string; label: string }[]; value: string; onChange: (k: string) => void }) {
  return (
    <div className="flex overflow-x-auto border-b border-rule">
      {tabs.map((t) => (
        <button
          key={t.key}
          onClick={() => onChange(t.key)}
          className={`-mb-px shrink-0 whitespace-nowrap border-b-2 px-3 py-1.5 num text-[11.5px] ${value === t.key ? "border-accent text-ink" : "border-transparent text-ink-3 hover:text-ink-2"}`}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function Empty({ children }: { children: React.ReactNode }) {
  return <div className="border border-dashed border-rule px-4 py-8 text-center text-[12px] text-ink-3">{children}</div>;
}

export function useAsync() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async <T,>(fn: () => Promise<T>): Promise<T | undefined> => {
    setBusy(true);
    setError(null);
    try {
      return await fn();
    } catch (e: any) {
      setError(e?.message ?? String(e));
      return undefined;
    } finally {
      setBusy(false);
    }
  };
  return { busy, error, run, setError };
}

export function NoImage() {
  return (
    <div className="p-3 sm:p-6">
      <Empty>
        No working image. Load one in{" "}
        <Link className="text-accent" href="/workspace">
          §1 Image Workspace
        </Link>
        .
      </Empty>
    </div>
  );
}
