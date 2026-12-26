"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_EVENTS_CACHE_PATH: Path = (
    Path(__file__).resolve().parents[2] / "data" / "processed" / "events_cache.json"
)
DEFAULT_FRONTEND_DIST_DIR: Path = Path(__file__).resolve().parents[2] / "frontend" / "dist"
DEFAULT_CORS_ORIGINS = "http://localhost:5173"


def _default_events_cache_path() -> Path:
    raw = os.environ.get("EVENTS_CACHE_PATH")
    if raw and raw.strip():
        return Path(raw.strip())
    return DEFAULT_EVENTS_CACHE_PATH


def _default_frontend_dist_dir() -> Path | None:
    raw = os.environ.get("FRONTEND_DIST_DIR")
    if raw is not None:
        stripped = raw.strip()
        return Path(stripped) if stripped else None
    return DEFAULT_FRONTEND_DIST_DIR


def _default_cors_origins() -> tuple[str, ...]:
    raw = os.environ.get("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    origins = tuple(origin.strip() for origin in raw.split(",") if origin.strip())
    return origins or (DEFAULT_CORS_ORIGINS,)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the FastAPI service."""

    events_cache_path: Path = field(default_factory=_default_events_cache_path)
    cors_origins: tuple[str, ...] = field(default_factory=_default_cors_origins)
    frontend_dist_dir: Path | None = field(default_factory=_default_frontend_dist_dir)
