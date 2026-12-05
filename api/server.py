"""FastAPI application entrypoint assembling modular routers and telemetry middleware."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from api import deps
from api.routes import agents, analytics, chat, tickets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_STATIC_ASSETS = {
    "brand-logo.png",
    "favicon.png",
    "logo.svg",
    "favicon.svg",
    "app.js",
    "styles.css",
}


def create_app() -> FastAPI:
    """Create and configure the modular FastAPI application."""
    application = FastAPI(
        title="Smart Customer Support Ticket Triage System",
        version="3.0.0",
        description="Modular FastAPI routing architecture powering the Heritage-themed AI Helpdesk UI.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_timing_header(request: Request, call_next: Any) -> Any:
        """Measure request duration and expose X-Process-Time-Ms telemetry header."""
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    application.include_router(analytics.router)
    application.include_router(tickets.router)
    application.include_router(agents.router)
    application.include_router(chat.router)

    # Local static asset serving (Vercel serves public/** via Edge CDN automatically)
    if not os.environ.get("VERCEL"):
        @application.get("/", include_in_schema=False)
        def serve_index() -> Any:
            """Serve the SPA entry page locally."""
            index_file = deps.PUBLIC_DIR / "index.html"
            if index_file.exists():
                return FileResponse(index_file)
            return {"status": "ok", "message": "Smart Customer Support Ticket Triage API"}

        @application.get("/{asset_name}", include_in_schema=False)
        def serve_root_asset(asset_name: str) -> Any:
            """Serve root-level static assets locally."""
            if asset_name in _STATIC_ASSETS:
                target = deps.PUBLIC_DIR / asset_name
                if target.is_file():
                    return FileResponse(target)
            raise HTTPException(status_code=404, detail="Asset not found")

        @application.get("/charts/{chart_name}", include_in_schema=False)
        def serve_chart_asset(chart_name: str) -> Any:
            """Serve EDA chart PNGs locally."""
            target = (deps.PUBLIC_DIR / "charts" / chart_name).resolve()
            if target.parent == (deps.PUBLIC_DIR / "charts").resolve() and target.is_file():
                return FileResponse(target)
            raise HTTPException(status_code=404, detail="Chart not found")

    return application


app = create_app()
