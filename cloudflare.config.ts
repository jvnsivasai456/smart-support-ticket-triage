import { bindings, defineConfig } from "cf/config";

export default defineConfig({
  worker: {
    name: "smart-triage-edge-worker",
    compatibilityDate: "2026-12-05",
    compatibilityFlags: ["nodejs_compat"],
    entrypoint: "./src/index.ts",
    assets: {
      htmlHandling: "auto-trailing-slash",
      notFoundHandling: "single-page-application",
      runWorkerFirst: ["/api/*", "/docs", "/redoc", "/openapi.json", "/charts/*"],
    },
    observability: {
      enabled: true,
      logs: {
        enabled: true,
        headSamplingRate: 1,
      },
      traces: {
        enabled: true,
        headSamplingRate: 0.1,
      },
    },
    env: {
      ASSETS: bindings.assets(),
      ORIGIN_API_URL: bindings.text("http://127.0.0.1:8501"),
    },
  },
});
