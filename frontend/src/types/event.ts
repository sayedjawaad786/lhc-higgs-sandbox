export type EventChannel = '4e' | '4mu' | '2e2mu';
export type PdgId = 11 | 13;
export type ParticleType = 'electron' | 'muon';
export type Charge = -1 | 1;
export type EventSortField = 'event_id' | 'm4l_gev' | 'anomaly_score';
export type SortOrder = 'asc' | 'desc';

/** Single reconstructed lepton track in GeV natural units (c = 1). */
export interface TrackV1 {
  track_id: number;
  pdg_id: PdgId;
  particle: ParticleType;
  charge: Charge;
  pt_gev: number;
  eta: number;
  phi: number;
  energy_gev: number;
  px: number;
  py: number;
  pz: number;
}

/** Processed 4-lepton collision event payload matching contracts/event_schema.v1.json. */
export interface CollisionEventV1 {
  event_id: string;
  dataset_release: string;
  channel: EventChannel;
  m4l_gev: number;
  pair_masses_gev: [number, number];
  anomaly_score: number;
  is_anomaly: boolean;
  is_higgs_window: boolean;
  tracks: [TrackV1, TrackV1, TrackV1, TrackV1];
}

/** Lightweight event metadata payload returned by list endpoints. */
export interface EventSummaryV1 {
  event_id: string;
  dataset_release: string;
  channel: EventChannel;
  m4l_gev: number;
  pair_masses_gev: [number, number];
  anomaly_score: number;
  is_anomaly: boolean;
  is_higgs_window: boolean;
}

/** Paginated response wrapper for event summaries. */
export interface EventListResponse {
  total: number;
  limit: number;
  offset: number;
  items: EventSummaryV1[];
}

/** Single invariant-mass histogram bin with resonance and anomaly breakdowns. */
export interface HistogramBinV1 {
  bin_start_gev: number;
  bin_end_gev: number;
  count: number;
  higgs_window_count: number;
  anomaly_count: number;
}

/** Pre-binned invariant-mass distribution across a requested GeV window. */
export interface HistogramResponse {
  bin_width_gev: number;
  min_gev: number;
  max_gev: number;
  total_events: number;
  higgs_window_total: number;
  anomaly_total: number;
  bins: HistogramBinV1[];
}

/** Request payload for invariant-mass reconstruction of selected tracks. */
export interface ReconstructRequest {
  event_id: string;
  track_ids: number[];
}

/** Response payload for invariant-mass reconstruction and resonance labeling. */
export interface ReconstructResponse {
  invariant_mass_gev: number;
  resonance_label: string;
  is_valid_neutral_pair: boolean;
}

/** Service health summary reflecting the loaded event cache. */
export interface HealthResponse {
  status: 'ok';
  event_count: number;
  dataset_release: string;
  higgs_window_count: number;
  anomaly_count: number;
}

export interface EventQueryParams {
  channel?: EventChannel;
  higgs_only?: boolean;
  anomalies_only?: boolean;
  sort_by?: EventSortField;
  order?: SortOrder;
  limit?: number;
  offset?: number;
}

export interface HistogramQueryParams {
  bin_width_gev?: number;
  min_gev?: number;
  max_gev?: number;
  anomalies_only?: boolean;
}
