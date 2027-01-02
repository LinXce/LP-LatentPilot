import { tx, messageMap } from '../i18n/core.ts'
import { compactPoint, metricWindowSize } from './traces.ts'
import type { Plan } from '../flow/checkReport'
import type { Workflow, Params } from '../flow/types'

export const queuePageSize = 25
export const logPageSize = 120

export type Status =
  | 'queued'
  | 'starting'
  | 'running'
  | 'stopping'
  | 'verifying'
  | 'succeeded'
  | 'failed'
  | 'canceled'
  | 'stopped'
  | 'interrupted'
export const statuses: Record<Status, string> = messageMap({
  queued: '排队中',
  starting: '启动中',
  running: '运行中',
  stopping: '正在停止',
  verifying: '核验产物',
  succeeded: '已完成',
  failed: '运行失败',
  canceled: '已取消',
  stopped: '已停止',
  interrupted: '已中断',
})
export const finished = (s: Status) =>
  ['succeeded', 'failed', 'canceled', 'stopped', 'interrupted'].includes(s)
export const stages: Record<string, string> = messageMap({
  prepare: '准备模型与数据',
  'cache-latents': '图像缓存',
  'cache-text': '文本缓存',
  train: '训练',
  verify: '核验产物',
})
export interface GradientReport {
  layers: { layer: number; grad: number; weight: number; change: number }[]
  channels: { projection: string; channel: number; norm: number; ratio: number }[]
}
export interface Progress {
  moss_loss_q1?: number
  moss_loss_q2?: number
  moss_loss_q3?: number
  moss_loss_q4?: number
  moss_count_q1?: number
  moss_count_q2?: number
  moss_count_q3?: number
  moss_count_q4?: number
  moss_clean_share?: number
  moss_residual_peak?: number
  moss_residual_ratio?: number
  moss_residual_top8?: number
  moss_residual_layer?: number
  moss_residual_channel?: number
  allocated_mib?: number
  reserved_mib?: number
  update_seconds?: number
  total_update_seconds?: number
  average_loss?: number
  elapsed_seconds?: number
  time?: number
  examples?: number
  slider_mode?: 'paired' | 'text'
  stage_index?: number
  stage_count?: number
  stage_step?: number
  stage_steps?: number
  stage_inherited?: number
  stage_trainable?: number
  seq?: number
  gradient_layers?: number
  validation_loss?: number
  validation_examples?: number
  validation_id?: string
  validation_seconds?: number
  best_validation_loss?: number
  best_validation_step?: number
  gradients?: GradientReport
  step: number
  epoch: number
  total_steps: number
  total_epochs: number
  lr: number
  loss: number
  grad_norm: number
  it_per_sec: number
  eta_seconds: number
  images_per_sec: number
}
export interface Artifact {
  purpose?: string
  manual?: boolean
  prompt?: string
  step: number
  path: string
  id: string
  sha256: string
  bytes: number
  seed?: number
  width?: number
  height?: number
  ema?: boolean
  final?: boolean
  index?: number
  inspect_only?: boolean
}
export interface Report {
  // Present only on an explicit file check. The persisted report is unchanged.
  file_check?: {
    directory: 'ok' | 'unavailable' | 'unconfirmed'
    exports: string[]
    checkpoints: string[]
    samples: number
    documents: string[]
  }
  retired_count?: number
  integrity: string
  status: string
  issues: string[]
  warnings: string[]
  artifacts_checked: boolean
  documents?: string[]
  checkpoints: Artifact[]
  samples: Artifact[]
  exports: Artifact[]
  step: number
  metrics?: Record<string, number>
}
export interface LiveControls {
  step?: number
  revision: number
  paused: boolean
  pending: string
  message: string
  stop_step: number | null
}
export interface Annotation {
  revision: number
  starred: boolean
  note: string
}
export interface Run {
  annotation?: Annotation
  live?: LiveControls
  id: string
  created: number
  updated: number
  name: string
  target: string
  workflow: string
  device: string
  base_model: string
  adapter: string
  status: Status
  stage: string
  directory: string
  seq: number
  error: string
  start_step: number
  progress: Progress | null
  performance?: PerformanceEvent[]
  activity: Activity | null
  plan: Plan
  engine: string
  result?: Report | null
}
export interface Activity {
  live?: LiveControls
  event: string
  stage?: string
  items?: number
  completed?: number
  load_seconds?: number
  total?: number
  bytes?: number
  step?: number
  file?: string
  index?: number
  iteration?: number
  iterations?: number
  status?: Status
  message?: string
  shared_hits?: number
  encoding_device?: 'cpu' | 'cuda' | null
}
export type EventRow = Activity & { seq: number; time: number; plan?: Plan; start_step?: number }
export type PerformanceEvent = Activity & {
  seq: number
  time?: number
  clock?: string
  mean_ms?: Record<string, number>
  truncated?: boolean
  updates?: number
  kernel_profile?: boolean
  setup_seconds?: number
  projected_growth_bytes?: number
  free_bytes?: number
  budget_bytes?: number
  trigger?: string
  retry_after_steps?: number
}
const diagnosticLimits: Record<string, number> = {
  training: 1,
  kernel_profile: 1,
  activation_policy: 8,
  residency: 8,
}

function trackPerformance(run: Run, row: EventRow) {
  if (!Object.hasOwn(diagnosticLimits, row.event)) return
  const list = run.performance ?? []
  const limit = diagnosticLimits[row.event]
  const matches = list.filter((e) => e.event === row.event)
  const cutoff = matches.length >= limit ? matches[matches.length - limit].seq : -1
  run.performance = [...list.filter((e) => e.event !== row.event || e.seq > cutoff), row]
}
// Keep extension events intact. Reject a broken frame before publishing any of it.
export function readStreamBatch(data: string): EventRow[] | undefined {
  let rows: unknown
  try {
    rows = JSON.parse(data)
  } catch {
    return
  }
  if (!Array.isArray(rows)) return
  for (const row of rows) {
    if (!Number.isSafeInteger(row?.seq) || typeof row.event !== 'string') return
    if (row.event === 'progress' && row.gradients != null && !Array.isArray(row.gradients.layers)) return
  }
  return rows
}
export interface EventPage {
  events: EventRow[]
  seq: number
}
export interface History {
  operation?: { id: string; name: string }
  history_revision?: number
  deletable_count?: number
  last_finished?: string | null
  head?: Pick<Run, 'id' | 'status'> | null
  notices?: import('./completion').Notices
  active?: number
  total: number
  paused: boolean
  runs: Run[]
}
export interface Snapshot {
  sources?: Record<string, string>
  engine: string
  signature: string
  input_digest: string
  model_digest?: string | null
  initialization_digest?: string | null
  flow: Workflow
  target: string
  config: Record<string, Params>
  native: string
  plan: Plan
}
export function duration(n?: number) {
  if (n == null || !Number.isFinite(n) || n < 0) return '—'
  const seconds = Math.round(n),
    h = Math.floor(seconds / 3600),
    m = Math.floor(seconds / 60) % 60,
    s = seconds % 60
  return tx('{0}秒', (h ? tx('{0}时 ', h) : '') + (h || m ? tx('{0}分 ', m) : '') + s)
}
export function updateRate(stats: Record<string, number>) {
  const updates = stats.updated,
    elapsed = stats.update_seconds
  if (!Number.isSafeInteger(updates) || updates <= 0 || !Number.isFinite(elapsed) || elapsed <= 0) return
  const rate = updates / elapsed
  if (!Number.isFinite(rate)) return
  return speed(rate)
}
export function speed(n?: number) {
  if (!n || n <= 0 || !Number.isFinite(n)) return '—'
  return (n < 0.01 ? '<0.01' : n.toFixed(2)) + ' it/s'
}
type StepView = { progress: Pick<Progress, 'step'> | null; start_step: number; live?: LiveControls }
export const currentStep = (r: StepView) =>
  Math.max(r.live?.step ?? 0, r.progress?.step ?? r.start_step ?? 0)
export function percent(r: StepView & { plan: Pick<Plan, 'total_steps'> }) {
  const total = r.plan.total_steps
  return total > 0 ? Math.min(100, Math.max(0, (100 * currentStep(r)) / total)) : 0
}
type StageView = Pick<Run, 'stage' | 'status' | 'activity' | 'live'>
function activityText(r: StageView) {
  const a = r.activity
  if (a?.event === 'training_paused' || (r.live?.paused && !r.live.pending)) return tx('训练已暂停')
  if (a?.event === 'calibrating') return tx('通道校准 {0} / {1}', a.completed, a.total)
  if (a?.event === 'model_loading') return tx('加载底模投影 {0} / {1}', a.completed, a.total)
  if (a?.event === 'initializing') return tx('SVD 初始化 {0} / {1}', a.completed, a.total)
  if (a?.event === 'validating') return tx('第 {0} 步验证 {1} / {2}', a.step, a.completed, a.total)
  if (a?.event === 'saving') return tx('正在保存第 {0} 步', a.step)
  if (a?.event === 'sample_progress') return tx('采样 {0} / {1}', a.iteration, a.iterations)
  if (a?.event === 'download') return a.file ? tx('补齐 {0}', a.file) : tx('补齐模型')
  if (a?.event === 'cache' && (r.stage === 'cache-latents' || r.stage === 'cache-text'))
    return stages[r.stage] + ' ' + a.items + ' / ' + a.total
}

// Whether to show the optimizer rate is a property of the event, not its label.
export function stagePhase(r: StageView) {
  if (r.status !== 'running') return { text: statuses[r.status], training: false }
  const activity = activityText(r)
  return {
    text: activity || stages[r.stage] || statuses[r.status],
    training: r.stage === 'train' && activity === undefined,
  }
}
export function stageText(r: StageView) {
  return stagePhase(r).text
}
export function applyEvents(run: Run, rows: EventRow[], points: Progress[]) {
  const next = { ...run }
  const received: Progress[] = []
  const updates: Progress[] = []
  const events: EventRow[] = []
  for (const e of rows) {
    if (e.seq <= next.seq) continue
    if (e.seq !== next.seq + 1) return undefined
    next.seq = e.seq
    if (e.event === 'progress') {
      const point = e as EventRow & Progress
      // Keep the full report for the latest layer detail, never for each
      // log row. Plot and log can share the same compact measurement.
      const small = compactPoint(point)
      events.push(small)
      next.activity = small
      if (point.step > (next.progress?.step ?? 0)) {
        received.push(point)
        updates.push(small)
        next.progress = point
      }
      continue
    }
    events.push(e)
    trackPerformance(next, e)
    if (e.event === 'live' && e.live) {
      next.live = e.live
      continue
    }
    if (e.event === 'plan' && e.plan) {
      next.plan = e.plan
      next.start_step = e.start_step ?? next.start_step
      continue
    }
    if (e.event === 'status' && e.status && e.status in statuses) next.status = e.status!
    if (e.stage && e.stage !== next.stage && (e.event === 'stage' || e.event === 'status')) {
      next.stage = e.stage
      next.activity = null
    }
    if (!['warning', 'status', 'stage'].includes(e.event)) next.activity = e
  }
  return {
    run: next,
    events,
    received,
    points: updates.length ? points.concat(updates).slice(-metricWindowSize) : points,
  }
}
