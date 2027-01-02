import type { LayerReport, ResolutionUse, SourceUse } from './trainingReport.ts'
import type { Issue, Params, Origin } from './types.ts'

export interface MemorySchedule {
  checkpoint: 'off' | 'fixed' | 'host' | 'compact' | 'selective' | 'adaptive'
  auto_checkpoint?: boolean
  checkpoint_reason?: string
  checkpoint_span?: number
  checkpoint_eager?: boolean
  eager_bytes?: number
  eager_planned_bytes?: number
  policy: 'balanced' | 'speed' | 'memory'
  depth: number
  automatic: boolean
  dynamic_offload: boolean
  manual_blocks: number
  planned_blocks?: number
  pipeline_blocks?: number
  pipeline_reference?: number
  pipeline_planned_bytes?: number
  pipeline_window_bytes?: number
  planned_bytes?: number
  prefetch_host_limited?: boolean
  prefetch_host_bytes?: number
  prefetch_staging?: boolean
  device?: string
  available_bytes?: number
  shortfall_bytes?: number
  margin_bytes: number
}

// The optional live projection supersedes the budget-only estimate. Use the
// matching resident size, block count and reserve in every preflight summary.
export function placementEstimate(estimate: Check['estimates']) {
  const plan = estimate?.schedule
  const reserve = estimate?.reserve_bytes
  return {
    need:
      plan?.pipeline_planned_bytes ??
      plan?.eager_planned_bytes ??
      plan?.planned_bytes ??
      estimate?.estimated_device_bytes,
    live: plan?.available_bytes != null && plan.planned_bytes != null,
    blocks: plan?.planned_blocks ?? estimate?.offloaded_blocks,
    resident:
      plan?.planned_bytes != null && reserve != null
        ? Math.max(0, plan.planned_bytes - reserve)
        : estimate?.resident_model_bytes,
  }
}

// Reports are also read by history and previews without an active preflight.
export interface DataWindow {
  start: number
  end: number
  data_end: number
  epoch_offset: number
  total_epochs: number
  steps_per_epoch: number
  batches: number
  examples: number
}
export interface Plan {
  data_stages?: DataWindow[]
  stages?: {
    index: number
    start: number
    end: number
    steps: number
    warmup_steps: number
    learning_rate: number
    schedule: string
    stage_optimizer: string
    targets: string
    blocks: number[]
    projections: string[]
  }[]
  pending?: boolean
  examples: number
  batches: number
  steps_per_epoch: number
  warmup_steps?: number
  total_steps: number
  total_epochs: number
  batch_counts?: { size: number; batches: number }[]
  batch_min?: number
  batch_max?: number
  exposure?: number
  remaining_exposure?: number
  exposure_estimated?: boolean
  by_source?: SourceUse[]
  by_resolution?: ResolutionUse[]
  dropped?: number
  peak_tokens?: number
  validation_files?: number
}
export interface TokenStats {
  source_maximum?: number
  context_floor?: number
  template_suffix?: number
  minimum: number
  median: number
  p95: number
  maximum: number
  average: number
  count: number
  empty: number
  limit: number
  bins: { from: number; to: number; files: number }[]
}
export type ProjectionStorage = {
  source: Record<string, number>
  text_source?: Record<string, number>
  count: number
  loaded?: Record<string, number>
  quantized?: number
  preserved?: number
}
interface ModelInfo {
  projections?: ProjectionStorage
  files: Record<string, string[]>
  origins: Record<string, string[]>
  missing: string[]
  sizes: Record<string, number>
  revision: string
  repo: string
  offline: boolean
  download_bytes: number
  remaining_bytes: number
}
interface Dataset {
  caption_formats?: Record<string, number>
  caption_examples?: Record<string, { name: string; prompts: string[] }>
  slider_mode?: 'paired' | 'text'
  pairs?: number
  training_pairs?: number
  validation_pairs?: number
  resolutions?: { width: number; height: number; files: number }[]
  resolution_count?: number
  image_files: number
  training_shapes?: number
  merged_shapes?: number
  training_files?: number
  validation_files?: number
  validation_examples?: number
  unique_images: number
  unique_captions: number
  duplicate_files: number
  longest_caption_chars: number
  examples_per_subset: number[]
  regularization_examples?: { class?: number; preserve?: number }
  masked_items?: number
  buckets: { width: number; height: number; examples: number }[]
}
export type CheckState = 'checking' | 'failed' | 'ready' | 'download' | 'blocked'
export interface Check {
  batch_offer?: import('./batchAdvice').BatchAdvice
  acceleration?: import('./acceleration').AccelerationPlan
  operator_candidates?: Record<string, string>
  examples?: {
    data_start?: number
    data_end?: number
    data_by_epoch?: boolean
    caption_mode?: string
    name: string
    jpeg: string
    prompt: string
    bucket: [number, number]
    size: [number, number]
    repeats: number
    weight: number
    flip: boolean
    alpha_mask: boolean
    external_mask?: boolean
    regularization?: 'off' | 'class' | 'preserve'
    validation?: boolean
  }[]
  id: string
  state: CheckState
  scope: string
  expires?: number
  target?: string
  progress?: { bytes: number; total: number; file: string }
  reason?: string
  error?: Issue & { adjustment?: Params }
  guidance?: { kind: string; title: string; help: string }
  forecast?: import('./forecast').Forecast
  timeline?: import('./timeline').Timeline
  start_step?: number
  resume_changes?: { key: string; before?: boolean | number; after?: boolean | number }[]
  initial?: { mode: 'state' | 'weights'; origin?: Origin }
  plan?: Plan
  token_stats?: TokenStats | { unavailable: string }
  plan_pending?: string
  models?: ModelInfo
  dataset?: Dataset
  estimates?: {
    trainable: number
    layer_map?: LayerReport
    schedule?: MemorySchedule
    estimated_device_bytes?: number
    budget_device_bytes?: number
    resident_model_bytes?: number
    reserve_bytes?: number
    training_device_bytes?: number
    activation_device_bytes?: number
    checkpoint_host_bytes?: number
    offloaded_blocks?: number
    projection_host_bytes?: number
    optimizer_host_bytes?: number
    gradient_host_bytes?: number
    update_batch_bytes?: number
    conditioning_host_bytes?: number
    groups?: {
      index: number
      targets: number
      rank: number
      alpha: number
      learning_rate: number
      trainable: number
    }[]
  }
  targets?: number
  preview?: string
  signature?: string
  native?: string
  sources?: Record<string, string>
  effective?: Record<string, Params>
}
