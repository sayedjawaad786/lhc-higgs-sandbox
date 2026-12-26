import type {
  CollisionEventV1,
  EventListResponse,
  EventQueryParams,
  HealthResponse,
  HistogramQueryParams,
  HistogramResponse,
  ReconstructRequest,
  ReconstructResponse,
} from '../types/event.ts';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(`API error ${status}: ${detail}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

function resolveApiBaseUrl(): string {
  const raw: string | undefined = import.meta.env.VITE_API_BASE_URL;
  if (typeof raw !== 'string') {
    return '';
  }
  return raw.trim().replace(/\/+$/, '');
}

const API_BASE_URL = resolveApiBaseUrl();

function buildQueryString(params: Record<string, string | number | boolean | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) {
      search.set(key, String(value));
    }
  }
  const encoded = search.toString();
  return encoded.length > 0 ? `?${encoded}` : '';
}

interface ErrorPayload {
  detail?: unknown;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  });

  if (!response.ok) {
    let detail = response.statusText || 'Request failed';
    try {
      const payload = (await response.json()) as ErrorPayload;
      if (typeof payload.detail === 'string') {
        detail = payload.detail;
      }
    } catch {
      // Preserve HTTP statusText when body is not valid JSON.
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health', { signal });
}

export function fetchEvents(
  params: EventQueryParams = {},
  signal?: AbortSignal,
): Promise<EventListResponse> {
  const query = buildQueryString({
    channel: params.channel,
    higgs_only: params.higgs_only,
    anomalies_only: params.anomalies_only,
    sort_by: params.sort_by,
    order: params.order,
    limit: params.limit,
    offset: params.offset,
  });
  return requestJson<EventListResponse>(`/api/events${query}`, { signal });
}

export function fetchHistogram(
  params: HistogramQueryParams = {},
  signal?: AbortSignal,
): Promise<HistogramResponse> {
  const query = buildQueryString({
    bin_width_gev: params.bin_width_gev,
    min_gev: params.min_gev,
    max_gev: params.max_gev,
    anomalies_only: params.anomalies_only,
  });
  return requestJson<HistogramResponse>(`/api/events/histogram${query}`, { signal });
}

export function fetchEventById(
  eventId: string,
  signal?: AbortSignal,
): Promise<CollisionEventV1> {
  return requestJson<CollisionEventV1>(`/api/events/${encodeURIComponent(eventId)}`, { signal });
}

export function reconstructTracks(
  req: ReconstructRequest,
  signal?: AbortSignal,
): Promise<ReconstructResponse> {
  return requestJson<ReconstructResponse>('/api/reconstruct', {
    method: 'POST',
    body: JSON.stringify(req),
    signal,
  });
}
