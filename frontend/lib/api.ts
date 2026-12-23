// Typed client for the Equation2Image FastAPI backend (proxied at /api).

// Anonymous per-browser id. A public backend (E2I_SCOPE_BY_CLIENT=1) uses it to list and
// delete only what this browser created. It is random, carries no personal data, and is
// sent automatically with every same-origin request, including <img> and download links.
if (typeof document !== "undefined" && !/(?:^|;\s*)e2i_client=[0-9a-f]{32}(?:;|$)/.test(document.cookie)) {
  const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
  const secure = location.protocol === "https:" ? "; Secure" : "";
  document.cookie = `e2i_client=${id}; Path=/; Max-Age=31536000; SameSite=Lax${secure}`;
}

export type ParamSpec = {
  name: string;
  type: "int" | "float" | "choice" | "bool" | "object";
  default: unknown;
  description: string;
  min?: number;
  max?: number;
  options?: (string | number)[];
  log?: boolean;
};

export type MethodSpec = {
  name: string;
  title: string;
  family: string;
  status: "implemented" | "research_preview";
  representation: string;
  summary: string;
  budget: string | null;
  budget_values: number[];
  params: ParamSpec[];
};

export type ImageMeta = {
  id: string;
  name: string;
  category: string | null;
  source_format: string;
  source_size: [number, number];
  shape: [number, number, number];
  is_gray: boolean;
  normalisation: { steps: string[]; max_dim: number; align: number; force_gray: boolean };
  digest: string;
  created: number;
};

export type Rate = {
  model_bytes: number;
  raw_bytes_8bit: number;
  compression_ratio: number;
  bits_per_pixel: number;
  coefficient_count: number;
  retained_coefficient_pct: number;
};

export type Quality = {
  mse: number;
  rmse: number;
  mae: number;
  psnr: number | null;
  psnr_infinite: boolean;
  ssim: number;
  max_abs_error: number;
};

export type ModelSummary = {
  id: string;
  image_id: string | null;
  created: number;
  method: string;
  representation: string;
  status: string;
  colour_space: string;
  shape: [number, number, number];
  params: Record<string, unknown>;
  basis: Record<string, unknown>;
  arrays: Record<string, { dtype: string; shape: number[]; encoding: string }>;
  children: Record<string, { method: string; representation: string; params: Record<string, unknown> }>;
  meta: Record<string, any>;
  rate: Rate;
  imported?: boolean;
  value_histogram?: { edges: number[]; counts: number[]; n?: number };
};

export type Recon = {
  id: string;
  model_id: string;
  image_id?: string;
  decode: { decode_seconds: number; fraction_out_of_range_before_clip?: number; options?: Record<string, unknown>; wall_seconds?: number };
  quality?: Quality;
  rate?: Rate;
  shape: number[];
  inputs?: string[];
  evaluation?: string;
};

export type ExperimentRecord = Partial<Quality> &
  Partial<Rate> & {
    method: string;
    label?: string;
    params?: Record<string, unknown>;
    colour_space?: string;
    representation?: string;
    status?: string;
    encode_seconds?: number;
    decode_seconds?: number;
    encode_peak_bytes?: number | null;
    decode_peak_bytes?: number | null;
    wall_seconds?: number;
    budget_param?: string | null;
    budget_value?: number | null;
    pareto_psnr?: boolean;
    pareto_ssim?: boolean;
    satisfies?: boolean;
    model_id?: string;
    recon_id?: string;
    coefficient_histogram?: { edges: number[]; counts: number[]; n?: number };
    cache?: { intermediate: string; hit: boolean }[];
    error?: string | null;
  };

export type Job<T = any> = {
  id: string;
  kind: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  message: string;
  total: number;
  completed: number;
  created: number;
  started: number | null;
  finished: number | null;
  result?: T;
  error?: string | null;
  request: any;
};

export type B64Array = { shape: number[]; dtype: string; data: string };

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {}
    throw new ApiError(r.status, msg);
  }
  return r.json() as Promise<T>;
}

export const get = <T>(path: string) => fetch(`/api${path}`, { cache: "no-store" }).then((r) => handle<T>(r));
export const post = <T>(path: string, body?: unknown) =>
  fetch(`/api${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) }).then((r) => handle<T>(r));
export const postForm = <T>(path: string, form: FormData) => fetch(`/api${path}`, { method: "POST", body: form }).then((r) => handle<T>(r));
export const del = <T>(path: string) => fetch(`/api${path}`, { method: "DELETE" }).then((r) => handle<T>(r));

/** Decode a base64 little-endian float32 array into rows (number[][]) for plotting. */
export function decode2D(a: B64Array): number[][] {
  const bin = atob(a.data);
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const f = new Float32Array(buf);
  const [h, w] = a.shape;
  const rows: number[][] = new Array(h);
  for (let y = 0; y < h; y++) rows[y] = Array.from(f.subarray(y * w, (y + 1) * w));
  return rows;
}

export async function pollJob<T>(id: string, onUpdate: (j: Job<T>) => void, intervalMs = 700): Promise<Job<T>> {
  for (;;) {
    const j = await get<Job<T>>(`/jobs/${id}`);
    onUpdate(j);
    if (j.status === "done" || j.status === "error" || j.status === "cancelled") return j;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}

export const imageUrl = (id: string, cs = "rgb") => `/api/images/${id}/png?colour_space=${cs}`;
export const reconUrl = (id: string) => `/api/reconstructions/${id}/png`;
