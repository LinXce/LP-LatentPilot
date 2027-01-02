import { tx } from '../i18n/core.ts'
import { nextEpochEvent, type EpochWindow } from './dataTimeline.ts'
export const laneNames = {
  get weights() {
    return tx('权重')
  },
  get states() {
    return tx('检查点')
  },
  get images() {
    return tx('采样')
  },
  get validation() {
    return tx('验证')
  },
} as const
export type LaneKey = keyof typeof laneNames
export interface Lane {
  steps: number
  epochs: number
  initial: boolean
  final: boolean
  count: number
  copies: number
}
export interface Timeline {
  start: number
  end: number
  per: number
  data_stages?: EpochWindow[]
  minutes: number
  rates: [number, number][]
  sections: { start: number; end: number; warm: number; schedule: string }[]
  lanes: Partial<Record<LaneKey, Lane>>
}

export function nextEvent(plan: Timeline, lane: Lane, after: number) {
  if (after >= plan.end || !lane.count) return
  if (lane.initial && after < plan.start) return plan.start
  const cursor = Math.max(after, plan.start)
  const next = (period: number) => (period ? (Math.floor(cursor / period) + 1) * period : Infinity)
  const epoch = plan.data_stages?.length
    ? nextEpochEvent(plan.data_stages, cursor, lane.epochs)
    : next(lane.epochs * plan.per)
  const step = Math.min(next(lane.steps), epoch)
  if (step < plan.end) return step
  return lane.final ? plan.end : undefined
}

// Sample dense lanes by screen column, never allocating an item per training step.
export function eventMarks(plan: Timeline, lane: Lane, columns = 112) {
  const points: number[] = []
  let cursor = plan.start - 1
  while (cursor < plan.end && points.length <= columns) {
    const step = nextEvent(plan, lane, cursor)
    if (step == null) break
    points.push(step)
    cursor = step
    if (lane.count > columns) {
      const stride = (plan.end - plan.start) / columns
      const cell = Math.floor((step - plan.start) / stride)
      cursor = Math.max(cursor, plan.start + Math.ceil((cell + 1) * stride) - 1)
    }
  }
  if (lane.final && points.at(-1) !== plan.end) points.push(plan.end)
  return points
}

export function laneSummary(plan: Timeline, key: LaneKey, lane: Lane) {
  const labels = [
    lane.initial && tx('开始时'),
    lane.steps && tx('每 {0} 步', lane.steps),
    lane.epochs && tx('每 {0} 轮', lane.epochs),
    lane.final && tx('结束时'),
    key === 'states' && plan.minutes && tx('另每 {0} 分钟', plan.minutes),
    lane.copies > 1 && (key === 'weights' ? tx('含 EMA') : tx('每次 {0} 张', lane.copies)),
  ].filter(Boolean)
  return labels.join(' · ') || tx('无固定计划')
}
