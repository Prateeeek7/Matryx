"use client";

import katex from "katex";
import { useMemo } from "react";

export default function Tex({ tex, display = true, className = "" }: { tex: string; display?: boolean; className?: string }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, {
        displayMode: display,
        throwOnError: false,
        strict: "ignore",
        trust: false,
        maxExpand: 2000,
      });
    } catch (e) {
      return `<code>${String(e).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!)}</code>`;
    }
  }, [tex, display]);
  // inline maths must be phrasing content (it is used inside <p>)
  // display equations scroll inside their own box instead of widening the page
  return display ? (
    // relative: KaTeX's hidden MathML copy is absolutely positioned and must not escape the box
    <div className={`relative max-w-full overflow-x-auto overflow-y-hidden ${className}`} dangerouslySetInnerHTML={{ __html: html }} />
  ) : (
    <span className={className} dangerouslySetInnerHTML={{ __html: html }} />
  );
}

export function InlineTex({ tex }: { tex: string }) {
  const html = useMemo(
    () =>
      katex.renderToString(tex, {
        displayMode: false,
        throwOnError: false,
        strict: "ignore",
      }),
    [tex],
  );
  return <span dangerouslySetInnerHTML={{ __html: html }} />;
}
