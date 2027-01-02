import { tx } from '../i18n/core.ts'
import { blank, id, modelKey, adapterKey, selection, readWorkflow } from './graph.ts'
import { acceptsField, inlineParams } from './modules.ts'
import { unitFor } from './parameterUnits.ts'
import { isStageEnd, stageValue } from './dataStageUnits.ts'
import { durationChange, isDuration } from './duration.ts'
import { isWarmup, warmupChange } from './warmup.ts'
import { sizeChange, isSize } from './size.ts'
import { intervalFor } from './intervals.ts'
import { updateMode } from './conditional.ts'
import { wrapNodes } from './subflows.ts'
import type { Block, Field, Params, Snapshot, Workflow } from './types.ts'

const excluded = new Set([
  'data.subsets',
  'data.stages',
  'model.search_dirs',
  'training.extra_steps',
  'lora.groups',
])
export function portable(key: string, f?: Field) {
  return !!f && !f.path && !f.editorOnly && !excluded.has(key) && !key.startsWith('resume.')
}
export function fragment(
  w: Workflow,
  nodes: Block[],
  name: string,
  snapshot: Snapshot,
  pins: Record<string, string[]>,
  single?: Params,
) {
  if (!nodes.length || !name.trim()) throw Error(tx('请先选择节点并填写名称'))
  const result = blank(name.trim())
  const ids = new Set(nodes.map((n) => n.id))
  const left = Math.min(...nodes.map((n) => n.x)),
    top = Math.min(...nodes.map((n) => n.y))
  const specs = snapshot.capabilities.nodes
  const catalogFields = new Map(Object.values(snapshot.catalogs).flatMap((c) => Object.entries(c.fields)))
  const blocks = nodes.map((n) => {
    const spec = specs[n.kind]
    if (!spec || spec.version !== n.version) throw Error(tx('请先更新未知或不兼容的节点'))
    const params: Params = {}
    for (const [k, v] of Object.entries(
      nodes.length === 1 && single ? single : inlineParams(w, n, specs),
    )) {
      const field = catalogFields.get(k)
      if (!field || !acceptsField(n.kind, k, field.owner, spec))
        throw Error(tx('无法识别 {0}，请检查来源节点', k))
      if (portable(k, field)) params[k] = v
    }
    const block: Block = { id: n.id, x: n.x - left, y: n.y - top, kind: n.kind, version: n.version, params }
    if (n.kind === 'runtime' && n.acceleration && (nodes.length > 1 || !single))
      block.acceleration = n.acceleration
    if (n.label) block.label = n.label
    return block
  })
  if (nodes.length === 1 && !Object.keys(blocks[0].params).length) throw Error(tx('请选择要保存的参数'))
  result.nodes = blocks.length === 1 ? blocks : wrapNodes(blocks, ids, id(), result.name, pins)
  result.edges = w.edges
    .filter((e) => ids.has(e.source) && ids.has(e.target))
    .map(({ source, target, port, out }) => ({ source, target, port, out }))
  return readWorkflow(JSON.stringify(result))
}

export function applyPreset(
  w: Workflow,
  n: Block,
  source: Block,
  fields: Record<string, Field>,
  bound: Set<string>,
  snapshot: Snapshot,
): Block {
  const spec = snapshot.capabilities.nodes[n.kind]
  if (n.kind !== source.kind || source.version !== n.version || spec?.version !== n.version)
    throw Error(tx('预设与当前节点类型或版本不匹配'))
  const params = source.params
  const [base, method] = selection(w, n)
  const keys = Object.keys(params)
  if (!keys.length) throw Error(tx('请至少选择一个要应用的参数'))
  const slots = new Set<string>()
  for (const key of keys) {
    const field = fields[key]
    if (!portable(key, field) || !acceptsField(n.kind, key, field.owner, spec))
      throw Error(tx('当前底模或算法不支持 {0}', key))
    const unit = unitFor(key)
    if (unit && slots.has(unit.key)) throw Error(tx('预设包含两种互斥的单位，请保留一种'))
    if (unit) slots.add(unit.key)
    if (bound.has(key) || unit?.keys.some((k) => bound.has(k)))
      throw Error(tx('{0} 已由连线控制，请取消勾选或编辑来源节点', key))
    if ((key === modelKey && params[key] !== base) || (key === adapterKey && params[key] !== method))
      throw Error(tx('请先切换到相同的底模和微调算法，或将预设作为新节点添加'))
    if (n.kind === 'value' && !Object.hasOwn(n.params, key))
      throw Error(tx('参数值节点只能应用同一参数的预设'))
  }
  if (n.kind === 'value') return { ...n, params: { ...params } }
  let next = { ...n }
  for (const [key, value] of Object.entries(params)) {
    if (isSize(key)) {
      const params = { ...next.params, [key]: value }
      for (const unit of unitFor(key)!.keys) if (unit !== key) delete params[unit]
      next = { ...next, ...sizeChange({ ...next, params }, key, fields, value) }
    } else if (isStageEnd(key)) next = stageValue(next, key, Number(value))
    else if (isDuration(key)) next = { ...next, ...durationChange(next, key, fields, value) }
    else if (isWarmup(key)) next = { ...next, ...warmupChange(next, key, fields, value) }
    else if (intervalFor(key)) {
      const drafts = { ...next.drafts }
      delete drafts.interval
      const inactive = { ...next.inactive }
      delete inactive[key]
      next = { ...next, params: { ...next.params, [key]: value }, drafts, inactive }
    } else next = { ...next, ...updateMode(next.params, next.inactive, key, value, n.kind, fields) }
  }
  // Do not let a mode change silently park another selected setting.
  for (const [key, v] of Object.entries(params))
    if (v !== '' && next.params[key] !== v) throw Error(tx('请检查互斥设置 {0}', key))
  return next
}
