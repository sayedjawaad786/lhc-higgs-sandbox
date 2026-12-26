"""Stateless FastAPI application factory for the LHC Higgs-Hunt Sandbox."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings
from app.routers import events, health, reconstruct
from app.services.event_store import EventStore


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI app with startup-loaded event store."""
    effective_settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        try:
            store = EventStore.from_json_file(effective_settings.events_cache_path)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Failed to start API: missing event cache at "
                f"{effective_settings.events_cache_path}"
            ) from exc
        app_instance.state.event_store = store
        yield

    application = FastAPI(
        title="LHC 3D Collision Replay & Higgs-Hunt Sandbox API",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(effective_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    # Register API routers first so unknown /api/* paths always return JSON 404.
    application.include_router(health.router)
    application.include_router(events.router)
    application.include_router(reconstruct.router)

    dist_dir = effective_settings.frontend_dist_dir
    if dist_dir is not None and dist_dir.is_dir():
        index_file = dist_dir / "index.html"
        if index_file.is_file():
            assets_dir = dist_dir / "assets"
            if assets_dir.is_dir():
                application.mount(
                    "/assets",
                    StaticFiles(directory=assets_dir),
                    name="frontend-assets",
                )

            favicon_file = dist_dir / "favicon.svg"
            if favicon_file.is_file():

                @application.get("/favicon.svg", include_in_schema=False)
                def serve_favicon() -> FileResponse:
                    return FileResponse(favicon_file)

            @application.get("/", include_in_schema=False)
            def serve_index() -> FileResponse:
                return FileResponse(index_file)

    return application


app = create_app()
