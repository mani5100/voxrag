import type { NextConfig } from "next";

// The RAG API is reached through src/app/api/rag/[...path]/route.ts; set RAG_URL to its address
// (default http://localhost:8000).
const nextConfig: NextConfig = {
  // Dev only: lets `next dev` be opened through a Cloudflare quick tunnel (cloudflared).
  allowedDevOrigins: ["*.trycloudflare.com"],
  // The Docker image runs .next/standalone/server.js: only the files the app needs, no node_modules.
  output: "standalone",
  cacheComponents: true,
  partialPrefetching: true,
  async redirects() {
    return [
      { source: "/", destination: "/chat", permanent: false },
      // The documents page used to be admin-only; everyone has documents now.
      { source: "/admin", destination: "/documents", permanent: false },
      { source: "/admin/documents", destination: "/documents", permanent: false },
    ];
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
