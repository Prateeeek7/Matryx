import type { NextConfig } from "next";

const API = process.env.E2I_API_URL ?? "http://127.0.0.1:8765";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Same-origin /api/* is proxied to the FastAPI backend.
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};

export default nextConfig;
