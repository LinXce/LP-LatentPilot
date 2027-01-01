export const laneNames = { weights: '权重', states: '检查点', images: '采样', validation: '验证' } as const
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
  const step = Math.min(next(lane.steps), next(lane.epochs * plan.per))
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
    lane.initial && '开始时',
    lane.steps && '每 ' + lane.steps + ' 步',
    lane.epochs && '每 ' + lane.epochs + ' 轮',
    lane.final && '结束时',
    key === 'states' && plan.minutes && '另每 ' + plan.minutes + ' 分钟',
    lane.copies > 1 && (key === 'weights' ? '含 EMA' : '每次 ' + lane.copies + ' 张'),
  ].filter(Boolean)
  return labels.join(' · ') || '无固定计划'
}
