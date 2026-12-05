/**
 * Cloudflare Worker edge entrypoint:
 * - Serves static SPA assets (`public/`) directly from Workers Static Assets.
 * - Streams `/api/*`, `/docs`, `/openapi.json`, and `/charts/*` to the FastAPI origin
 *   (local Uvicorn in dev, or a Cloudflare Tunnel hostname in production).
 */

const PROXIED_PREFIXES = ["/api/", "/docs", "/redoc", "/openapi.json", "/charts/"];

function isProxiedPath(pathname: string): boolean {
  return pathname === "/api" || PROXIED_PREFIXES.some((prefix) => pathname.startsWith(prefix));
}

function buildUpstreamUrl(requestUrl: URL, originBase: string): URL {
  const base = originBase.replace(/\/+$/, "");
  return new URL(`${base}${requestUrl.pathname}${requestUrl.search}`);
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const incomingUrl = new URL(request.url);
    const startMs = Date.now();

    if (!isProxiedPath(incomingUrl.pathname)) {
      return env.ASSETS.fetch(request);
    }

    const originBase = (env.ORIGIN_API_URL || "http://127.0.0.1:8501").trim();
    let targetUrl: URL;
    try {
      targetUrl = buildUpstreamUrl(incomingUrl, originBase);
    } catch (err) {
      console.error(
        JSON.stringify({
          level: "error",
          message: "invalid ORIGIN_API_URL",
          originBase,
          error: err instanceof Error ? err.message : String(err),
        })
      );
      return Response.json({ error: "Invalid ORIGIN_API_URL configuration" }, { status: 500 });
    }

    const headers = new Headers(request.headers);
    headers.delete("host");
    headers.set("X-Forwarded-Host", incomingUrl.host);
    headers.set("X-Forwarded-Proto", incomingUrl.protocol.replace(":", ""));

    const hasBody = request.method !== "GET" && request.method !== "HEAD";

    try {
      const upstreamResponse = await fetch(targetUrl.toString(), {
        method: request.method,
        headers,
        body: hasBody ? request.body : undefined,
        redirect: "manual",
      });

      const responseHeaders = new Headers(upstreamResponse.headers);
      responseHeaders.set("X-Edge-Worker", "smart-triage-edge-worker");

      ctx.waitUntil(
        Promise.resolve().then(() => {
          console.log(
            JSON.stringify({
              level: "info",
              message: "proxy_request",
              method: request.method,
              path: incomingUrl.pathname,
              status: upstreamResponse.status,
              durationMs: Date.now() - startMs,
            })
          );
        })
      );

      return new Response(upstreamResponse.body, {
        status: upstreamResponse.status,
        statusText: upstreamResponse.statusText,
        headers: responseHeaders,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(
        JSON.stringify({
          level: "error",
          message: "upstream_origin_unreachable",
          method: request.method,
          path: incomingUrl.pathname,
          targetOrigin: targetUrl.origin,
          error: message,
        })
      );
      return Response.json(
        {
          error: "FastAPI origin unreachable from Cloudflare Worker",
          path: incomingUrl.pathname,
          origin: targetUrl.origin,
          detail: message,
        },
        { status: 502 }
      );
    }
  },
} satisfies ExportedHandler<Env>;
