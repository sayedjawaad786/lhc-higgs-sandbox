"""Health-check router exposing loaded cache metadata."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.schemas import HealthResponse
from app.services.event_store import EventStore, get_event_store

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    store: Annotated[EventStore, Depends(get_event_store)],
) -> HealthResponse:
    """Return service health and summary counts from the loaded event cache."""
    return HealthResponse(
        status="ok",
        event_count=store.event_count,
        dataset_release=store.dataset_release,
        higgs_window_count=store.higgs_window_count,
        anomaly_count=store.anomaly_count,
    )
