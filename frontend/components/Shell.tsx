"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { imageUrl } from "@/lib/api";
import { LabProvider, useLab } from "@/lib/state";

export const CONVERT = [
  { href: "/image-to-equation", label: "Image → Equation", n: "→" },
  { href: "/equation-to-image", label: "Equation → Image", n: "←" },
];

export const NAV = [
  { href: "/workspace", label: "Image Workspace", n: "1" },
  { href: "/extraction", label: "Mathematical Extraction", n: "2" },
  { href: "/equations", label: "Equation Explorer", n: "3" },
  { href: "/reconstruction", label: "Reconstruction Lab", n: "4" },
  { href: "/compare", label: "Comparative Analysis", n: "5" },
  { href: "/experiments", label: "Experiments", n: "6" },
  { href: "/docs", label: "Documentation", n: "7" },
];

function Sidebar({ className = "" }: { className?: string }) {
  const path = usePathname();
  const { image, backend, modelId } = useLab();
  return (
    <aside className={`flex h-[100dvh] w-[226px] shrink-0 flex-col border-r border-rule bg-panel ${className}`}>
      <div className="border-b border-rule px-4 py-3.5">
        <div className="text-[14px] font-semibold tracking-tight">Equation2Image</div>
        <div className="label mt-0.5">computational imaging lab</div>
      </div>
      <nav className="flex-1 overflow-y-auto py-2">
        <div className="label px-4 pt-1 pb-1">convert</div>
        {CONVERT.map((n) => {
          const active = path.startsWith(n.href);
          return (
            <Link
              key={n.href}
              href={n.href}
              className={`flex items-baseline gap-2.5 border-l-2 px-4 py-[9px] text-[13px] lg:py-[6px] lg:text-[12.5px] ${active ? "border-accent bg-accent-soft/60 text-ink" : "border-transparent text-ink-2 hover:bg-sunk"}`}
            >
              <span className="num w-3 text-[10.5px] text-accent">{n.n}</span>
              {n.label}
            </Link>
          );
        })}
        <div className="label mt-2 border-t border-rule px-4 pt-2.5 pb-1">laboratory</div>
        {NAV.map((n) => {
          const active = path.startsWith(n.href);
          return (
            <Link
              key={n.href}
              href={n.href}
              className={`flex items-baseline gap-2.5 border-l-2 px-4 py-[9px] text-[13px] lg:py-[6px] lg:text-[12.5px] ${active ? "border-accent bg-accent-soft/60 text-ink" : "border-transparent text-ink-2 hover:bg-sunk"}`}
            >
              <span className="num w-3 text-[10.5px] text-ink-3">{n.n}</span>
              {n.label}
            </Link>
          );
        })}
      </nav>
      <div className="border-t border-rule px-4 py-3 text-[11px]">
        <div className="label mb-1.5">working image</div>
        {image ? (
          <div className="flex gap-2.5">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={imageUrl(image.id)} alt="" className="h-12 w-12 border border-rule object-cover [image-rendering:pixelated]" />
            <div className="num min-w-0 leading-tight text-ink-2">
              <div className="truncate text-ink">{image.name}</div>
              <div>
                {image.shape[1]}×{image.shape[0]}×{image.shape[2]}
              </div>
              <div className="truncate text-ink-3">{image.digest.slice(0, 10)}</div>
            </div>
          </div>
        ) : (
          <div className="text-ink-3">none — load one in §1</div>
        )}
        <div className="label mt-3 mb-1">active model</div>
        <div className="num truncate text-ink-2">{modelId ?? "—"}</div>
        <div className="mt-3 flex items-center gap-1.5">
          <span className={`inline-block h-[7px] w-[7px] ${backend === "up" ? "bg-accent-2" : backend === "down" ? "bg-err" : "bg-ink-3"}`} />
          <span className="num text-ink-3">backend {backend}</span>
        </div>
      </div>
    </aside>
  );
}

function MobileBar({ onMenu }: { onMenu: () => void }) {
  const path = usePathname();
  const current = [...CONVERT, ...NAV].find((n) => path.startsWith(n.href));
  return (
    <header className="sticky top-0 z-30 flex items-center gap-3 border-b border-rule bg-panel px-3 py-2 lg:hidden">
      <button onClick={onMenu} aria-label="Open navigation" className="-ml-1 flex h-9 w-9 items-center justify-center border border-rule bg-paper text-ink">
        <svg width="16" height="12" viewBox="0 0 16 12" aria-hidden="true">
          <path d="M0 1h16M0 6h16M0 11h16" stroke="currentColor" strokeWidth="1.5" />
        </svg>
      </button>
      <div className="min-w-0">
        <div className="text-[13px] font-semibold leading-tight tracking-tight">Equation2Image</div>
        <div className="label truncate">{current?.label ?? ""}</div>
      </div>
    </header>
  );
}

export default function Shell({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const path = usePathname();
  useEffect(() => setOpen(false), [path]); // close the drawer after navigating
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [open]);
  return (
    <LabProvider>
      <div className="flex min-h-screen">
        {/* large screens: fixed sidebar */}
        <Sidebar className="sticky top-0 hidden lg:flex" />
        {/* small screens: the same navigation as a drawer */}
        {open && (
          <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true">
            <div className="absolute inset-0 bg-ink/30" onClick={() => setOpen(false)} />
            <Sidebar className="relative z-10 shadow-xl" />
          </div>
        )}
        <div className="flex min-w-0 flex-1 flex-col">
          <MobileBar onMenu={() => setOpen(true)} />
          <main className="min-w-0 flex-1">{children}</main>
        </div>
      </div>
    </LabProvider>
  );
}
