from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from atlas_rag.api.routes import router

APP_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = APP_ROOT / "ui" / "static"


def create_app() -> FastAPI:
    app = FastAPI(
        title="AtlasRAG",
        description="Production-grade hybrid RAG copilot",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    app.mount("/app", StaticFiles(directory=str(STATIC_DIR)), name="app")

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/app/index.html")

    return app


app = create_app()
