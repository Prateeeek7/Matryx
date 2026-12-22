export function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(Math.max(1, digits - 2));
  return Number(v.toPrecision(digits)).toString();
}

export function bytes(n: number | null | undefined): string {
  if (n === null || n === undefined) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / 1024 / 1024).toFixed(2)} MiB`;
}

export function secs(s: number | null | undefined): string {
  if (s === null || s === undefined) return "—";
  if (s < 1e-3) return `${(s * 1e6).toFixed(0)} µs`;
  if (s < 1) return `${(s * 1e3).toFixed(1)} ms`;
  return `${s.toFixed(2)} s`;
}

export function psnr(q: { psnr?: number | null; psnr_infinite?: boolean } | undefined): string {
  if (!q) return "—";
  if (q.psnr_infinite) return "∞";
  return q.psnr == null ? "—" : `${q.psnr.toFixed(2)} dB`;
}

export const REPRESENTATION_TEXT: Record<string, { short: string; text: string }> = {
  exact_numerical: {
    short: "exact numerical",
    text: "Invertible transform with every coefficient in float64; decoding equals the working image to floating-point round-off (verified at encode time).",
  },
  lossless_storage: {
    short: "lossless storage",
    text: "Decoding reproduces the identical 8-bit image (verified). Equivalent to storing the raster: a baseline, not a compact formula.",
  },
  lossy_approximation: {
    short: "lossy approximation",
    text: "A retained subset of coefficients and/or quantised values. The error is measured, never estimated.",
  },
  geometric_approximation: {
    short: "geometric approximation",
    text: "Curves and filled regions. Describes structure, not pixel values; scored by the same metrics for comparability.",
  },
};

export const METHOD_COLOURS = [
  "#1b6670", "#b0602a", "#4a6fa5", "#6b8e3d", "#8a4f7d", "#3c8d93", "#a3843b", "#5b5f97",
  "#9c3434", "#2f7d5b", "#7a6a56", "#c07a8a", "#44607a", "#8c8c3c", "#555b63",
];

export function colourFor(key: string, keys: string[]): string {
  const i = Math.max(0, keys.indexOf(key));
  return METHOD_COLOURS[i % METHOD_COLOURS.length];
}
