import { tx } from '../i18n/core.ts'
import { branchIndex, remapSubsetKeys } from './branches.ts'
import { before, id, link, modelChain, newBlock } from './graph.ts'
import { freeColumnY, height, width } from './dimensions.ts'
import { effective } from './modules.ts'
import {
  endStep,
  endEpoch,
  stageEndKey,
  stageDefault,
  stageLimit,
  stageValue,
  type StageEnd,
} from './dataStageUnits.ts'
import { mpKey, multiKey, resolutionKey, stepKey } from './size.ts'
import { exceedsCapacity } from './workflowSize.ts'
import type { Block, Workflow } from './types.ts'

export { endStep, endEpoch }
export const maxDataStages = 32
export const maxEnd = stageLimit(endStep)

export function sources(w: Workflow, processor?: Block) {
  if (processor?.kind !== 'dataset') return []
  const { incoming, byId } = branchIndex(w)
  return (incoming.get(processor.id) ?? []).flatMap((e) =>
    e.port === 'subset' ? (byId.get(e.source) ?? []) : [],
  )
}

export function settingsText(w: Workflow, processor?: Block) {
  if (!processor) return tx('未连接')
  const p = effective(w, processor)
  const sizes = p[multiKey]
  if (Array.isArray(sizes)) return sizes.join(' / ')
  if (p[mpKey]) return p[mpKey] + ' MP'
  return String(p[resolutionKey] ?? 1024)
}

export function dataStages(w: Workflow, schedule?: Block) {
  const { incoming, byId } = branchIndex(w)
  if (schedule?.kind !== 'data_schedule') return []
  const stages = (incoming.get(schedule.id) ?? [])
    .flatMap((e) => {
      const stage = byId.get(e.source)
      if (e.port !== 'data_stage' || stage?.kind !== 'data_stage') return []
      const unit = stageEndKey(stage.params)
      return [
        {
          stage,
          unit,
          end: Number(stage.params[unit] ?? stageDefault(unit)),
          processor: before(w, stage.id, 'data'),
        },
      ]
    })
    .sort((a, b) => a.end - b.end)
  return stages.map((row, i) => ({ ...row, start: i ? stages[i - 1].end + 1 : 1 }))
}

export function modelDuration(w: Workflow, task: Block, unit: StageEnd = endStep) {
  const { stages } = modelChain(w, task.id)
  if (!stages.length) return 0
  let end = 0
  for (const stage of stages) {
    const p = effective(w, stage)
    if (!!p['training.max_epochs'] !== (unit === endEpoch)) return -1
    end += Number(p['training.max_epochs'] || (p['training.max_steps'] ?? 100))
  }
  return end
}

export function scheduleFor(w: Workflow, host: Block) {
  if (host.kind === 'data_schedule') return host
  if (host.kind === 'train') {
    const source = before(w, host.id, 'data')
    return source?.kind === 'data_schedule' ? source : undefined
  }
  if (host.kind === 'data_stage') {
    const { outgoing, byId } = branchIndex(w)
    const edge = outgoing.get(host.id)?.find((e) => e.port === 'data_stage')
    return edge && byId.get(edge.target)
  }
}

function sharedWithOthers(w: Workflow, n: Block) {
  return (branchIndex(w).outgoing.get(n.id)?.length ?? 0) > 1
}

// Only the inclusive end is persisted. The editable start is another view
// of the previous stage's end, so both ends change in a single undo step.
export function stageBoundary(w: Workflow, host: Block) {
  const rows = dataStages(w, scheduleFor(w, host))
  const i = rows.findIndex((r) => r.stage.id === host.id)
  const previous = rows[i - 1]
  const current = rows[i]
  const shared = sharedWithOthers(w, host) || !!(previous && sharedWithOthers(w, previous.stage))
  return {
    current,
    previous,
    shared,
    editable: !!previous && !shared && current.unit === previous.unit,
    min: previous ? previous.start + 1 : 1,
    max: current?.end ?? 1,
    start: current?.start ?? 1,
  }
}

export function changeStageStart(w: Workflow, host: Block, start: number) {
  const { previous, editable, min, max } = stageBoundary(w, host)
  if (!editable || !previous) return
  if (!Number.isSafeInteger(start) || start < min || start > max)
    throw Error(tx('开始位置应为 {0} 到 {1} 之间的整数', min, max))
  if (start === previous.end + 1) return
  return {
    nodes: w.nodes.map((n) => (n.id === previous.stage.id ? stageValue(n, previous.unit, start - 1) : n)),
  }
}

// Crossing another endpoint must not silently swap the two datasets. Keep
// the existing order and move only endpoints that would leave an empty range.
export function changeStageEnd(w: Workflow, host: Block, unit: StageEnd, end: number) {
  const rows = dataStages(w, scheduleFor(w, host))
  const index = rows.findIndex((row) => row.stage.id === host.id)
  const limit = stageLimit(unit)
  if (!Number.isSafeInteger(end) || end < 1 || end > limit)
    throw Error(tx('结束位置应为 1 到 {0} 之间的整数', limit))
  const changed = new Map([[host.id, stageValue(host, unit, end)]])
  if (index >= 0 && rows.every((r) => r.unit === unit && r.end >= r.start)) {
    if (end < rows[index].start)
      throw Error(tx('结束位置不能早于起点 {0}，请先调整开始位置。', rows[index].start))
    for (const next of rows.slice(index + 1)) {
      if (next.end > end) break
      if (end === limit || sharedWithOthers(w, host) || sharedWithOthers(w, next.stage))
        throw Error(tx('请为后续阶段保留至少一个步数或轮次。'))
      changed.set(next.stage.id, stageValue(next.stage, unit, ++end))
    }
  }
  return { nodes: w.nodes.map((n) => changed.get(n.id) ?? n), shifted: changed.size - 1 }
}

// Switch the whole schedule, not just the selected endpoint. A previous
// draft is restored only in its original unit, never interpreted as a ratio.
export function switchDataUnits(w: Workflow, host: Block, unit: StageEnd) {
  const schedule = scheduleFor(w, host)
  const rows = dataStages(w, schedule)
  const stages = rows.length ? rows.map((r) => r.stage) : host.kind === 'data_stage' ? [host] : []
  if (
    !stages.length ||
    stages.every((n) => stageEndKey(n.params) === unit && !(endStep in n.params && endEpoch in n.params))
  )
    return
  if (stages.some((n) => sharedWithOthers(w, n)))
    throw Error(tx('有阶段被多条排布共用，请先复制共用阶段再切换单位。'))
  const replacements = new Map<string, Block>()
  let last = 0
  for (const [i, stage] of stages.entries()) {
    const saved = Number(stage.params[unit] ?? stage.inactive?.[unit])
    const limit = stageLimit(unit) - (stages.length - 1 - i)
    const next =
      Number.isSafeInteger(saved) && saved > last && saved <= limit
        ? saved
        : Math.min(last + stageDefault(unit), limit)
    replacements.set(stage.id, stageValue(stage, unit, next))
    last = next
  }
  return { nodes: w.nodes.map((n) => replacements.get(n.id) ?? n) }
}

export function sharedStageData(w: Workflow, processor?: Block) {
  const entries = sources(w, processor)
  return (
    !!processor &&
    !!entries.length &&
    entries.every((n) => n.kind === 'subset') &&
    (sharedWithOthers(w, processor) || entries.some((n) => sharedWithOthers(w, n)))
  )
}

// Detach this stage from other dataset consumers without changing any
// other stage, its subset overrides or the ordering of its source links.
export function separateStageData(w: Workflow, stage: Block) {
  const processor = before(w, stage.id, 'data')
  if (!processor || !sharedStageData(w, processor)) return
  if (sharedWithOthers(w, stage)) throw Error(tx('该阶段被多个排布共用，请先为当前排布复制阶段节点。'))
  const nodes = [...w.nodes],
    copies = new Map<string, string>()
  const clone = (n: Block, y: number) => {
    const copy = { ...n, id: id(), group: undefined, bundle: undefined, y }
    copy.y = freeColumnY(nodes, copy)
    copies.set(n.id, copy.id)
    nodes.push(copy)
    return copy
  }
  const fork = sharedWithOthers(w, processor)
  const owner = fork ? clone(processor, stage.y) : processor
  const entries = sources(w, processor)
  // When a shared source occupies the requested row, leave it next to the
  // remaining processor if the row is free. Don't disturb hand-placed groups.
  if (!fork && entries.length === 1) {
    const src = entries[0]
    const { outgoing, byId } = branchIndex(w)
    const others = (outgoing.get(src.id) ?? []).filter((e) => e.target !== processor.id)
    const other = others.length === 1 && byId.get(others[0].target)
    if (
      other &&
      other.kind === 'dataset' &&
      !src.group &&
      !src.bundle &&
      Math.abs(src.y - owner.y) < 30 &&
      other.y !== owner.y
    ) {
      const moved = { ...src, y: other.y }
      const rest = nodes.filter((n) => n !== src)
      if (
        freeColumnY(rest, moved) === other.y &&
        freeColumnY([...rest, moved], { ...src, y: owner.y }) === owner.y
      )
        nodes[nodes.indexOf(src)] = moved
    }
  }
  const selected = entries.filter((n) => fork || sharedWithOthers(w, n)).map((n) => clone(n, owner.y))[0]
  if (!selected) return
  nodes[nodes.indexOf(owner)] = remapSubsetKeys(owner, copies)
  const edges = w.edges.flatMap((e) => {
    if (e.target === stage.id && e.port === 'data') return [{ ...e, source: owner.id }]
    const source = e.target === processor.id ? (copies.get(e.source) ?? e.source) : e.source
    const target = copies.get(e.target)
    if (target) return [e, { ...e, source, target }]
    return [source === e.source ? e : { ...e, source }]
  })
  if (exceedsCapacity(nodes.length, edges.length)) throw Error(tx('拆分会超出工作流容量'))
  return { change: { nodes, edges }, selected: entries.length === 1 ? selected.id : owner.id }
}

export type StageInput = {
  end: number
  resolution: number
  total?: number
  newSource: boolean
  unit?: StageEnd
}

// Insert a smaller opening stage before an existing processor, or append
// another branch. Neither the original processor nor shared datasets are edited.
export function addDataStage(w: Workflow, host: Block, input: StageInput) {
  const existing = scheduleFor(w, host)
  const rows = dataStages(w, existing)
  const last = rows.at(-1)
  const source = existing ? last?.processor : before(w, host.id, 'data')
  const entries = sources(w, source)
  if (source?.kind !== 'dataset' || !entries.length || entries.some((s) => s.kind !== 'subset'))
    throw Error(tx('请先连接普通数据集和数据集处理节点'))
  if (rows.length >= maxDataStages) throw Error(tx('一个排布最多 32 个阶段'))
  const { end, resolution, total } = input
  const unit = input.unit ?? last?.unit ?? endStep
  if (rows.some((r) => r.unit !== unit)) throw Error(tx('同一数据集排布不能混用步数和轮次'))
  if (!Number.isSafeInteger(end) || end <= (last?.end ?? 0) || end > stageLimit(unit))
    throw Error(
      unit === endEpoch ? tx('结束轮次必须递增且不超过 100 万') : tx('结束步数必须递增且不超过 1 亿'),
    )
  if (!existing && (!total || !Number.isSafeInteger(total) || total <= end || total > stageLimit(unit)))
    throw Error(
      unit === endEpoch ? tx('总轮次必须大于第一阶段结束轮次') : tx('总步数必须大于第一阶段结束步数'),
    )
  const params = { ...effective(w, source) }
  delete params[multiKey]
  delete params[mpKey]
  params[resolutionKey] = resolution
  if (Number(params[stepKey]) > resolution) params[stepKey] = 0
  const edges = w.edges.filter((e) => existing || e.target !== host.id || e.port !== 'data')
  const stageX = last?.stage.x ?? source.x + width(source) + 62
  const schedule = existing ?? newBlock('data_schedule', stageX + 310, source.y)
  const shift = existing ? 0 : Math.max(0, schedule.x + width(schedule) + 62 - host.x)
  // Insert a row before the old processor instead of putting the first
  // stage below every existing node in the column.
  const rowHeight = Math.max(208, height(source), ...entries.map(height)) + 46
  const rowY = existing ? source.y + rowHeight : source.y
  const nodes = w.nodes.map((n) => {
    if (shift && n.x >= host.x && n.id !== source.id) return { ...n, x: n.x + shift }
    if (!n.group && n.x >= source.x - (input.newSource ? 320 : 0) && n.x < stageX && n.y >= rowY)
      return { ...n, y: n.y + rowHeight }
    return n
  })
  const put = (n: Block) => {
    n.y = freeColumnY(nodes, n)
    nodes.push(n)
    return n
  }
  const attach = (processor: Block, end: number) => {
    const stage = put(newBlock('data_stage', stageX, processor.y, { [unit]: end }))
    edges.push(link(processor.id, stage.id, 'data'), link(stage.id, schedule.id, 'data_stage'))
    return stage
  }
  if (!existing) {
    put(schedule)
    edges.push(link(schedule.id, host.id, 'data', 'scheduled_data'))
  }
  const processor = put(newBlock('dataset', source.x, rowY, params))
  const fresh = input.newSource
    ? put(newBlock('subset', source.x - 310, processor.y, { 'data.caption_format': 'auto' }))
    : undefined
  for (const set of fresh ? [fresh] : entries) edges.push(link(set.id, processor.id, 'subset'))
  const stage = attach(processor, end)
  if (!existing)
    attach(
      nodes.find((n) => n.id === source.id)!,
      total!,
    )
  if (exceedsCapacity(nodes.length, edges.length)) throw Error(tx('应用后将超出画布容量'))
  return { change: { nodes, edges }, schedule, processor, stage, fresh }
}
