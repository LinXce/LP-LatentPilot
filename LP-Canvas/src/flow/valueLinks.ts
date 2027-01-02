import { tx } from '../i18n/core.ts'
import type { Block, Field, Spec, Workflow, Params } from './types.ts'
import { branchIndex } from './branches.ts'
import { unitFor } from './parameterUnits.ts'
import { isWarmup, warmupStart } from './warmup.ts'
import { sliderEnabled } from './slider.ts'
import { checkpointKey, autoCheckpointKey } from './checkpointMode.ts'

export function grouped(w: Workflow, host: Block) {
  return (
    host.kind === 'new_lora' &&
    !!branchIndex(w)
      .incoming.get(host.id)
      ?.some((e) => e.port === 'group')
  )
}
export const groupScope = ['lora.targets', 'lora.blocks', 'lora.projections']
export function shareable(key: string, f: Field) {
  return (
    !f.path &&
    ![
      'data.subsets',
      'data.stages',
      'data.end_step',
      'data.end_epoch',
      'data.slider_mode',
      'lora.groups',
      'lora.block_ranks',
      'model.search_dirs',
      'output.name',
      'training.stages',
      autoCheckpointKey,
    ].includes(key) &&
    !/^(components|model|resume)\./.test(key)
  )
}
export function acceptsField(kind: string, key: string, owner: string, spec?: Spec) {
  if (spec?.fields) return spec.fields.includes(key)
  // A module can refine an existing module. The engine checks the complete
  // ownership chain when publishing its catalog.
  if (spec?.module) return spec.module.fields.includes(key)
  if (kind === 'new_lora') return owner === 'adapter' && key.startsWith('lora.')
  return kind === 'value' || owner === kind
}
export function providers(w: Workflow, host: Block) {
  const { incoming, byId } = branchIndex(w)
  const sources = new Map<string, Block>()
  for (const e of incoming.get(host.id) ?? []) {
    if (e.port !== 'value' || e.out !== 'value') continue
    const src = byId.get(e.source)
    if (src?.kind === 'value' && Object.keys(src.params).length === 1)
      sources.set(Object.keys(src.params)[0], src)
  }
  return sources
}
// An exclusive pair owns one slot regardless of unit. Keep the source map
// one-to-one so that moving a connection never duplicates an edge.
export function providedKeys(sources: Map<string, Block>) {
  const provided = [...sources.keys()].flatMap((k) => unitFor(k)?.keys ?? [k])
  if (sources.has(checkpointKey)) provided.push(autoCheckpointKey)
  // Keep a local DoRA rate in the draft when a shared switch selects plain LoRA.
  if (sources.get('lora.dora')?.params['lora.dora'] === false && !sources.has('lora.dora_lr_ratio'))
    provided.push('lora.dora_lr_ratio')
  // A shared zero disables warmup on every recipient. Leave each local
  // starting rate in its own draft for reconnecting or re-enabling.
  for (const [k, source] of sources) {
    if (isWarmup(k) && source.params[k] === 0 && !sources.has(warmupStart)) provided.push(warmupStart)
  }
  return provided
}
export function providerFor(sources: Map<string, Block>, key: string) {
  const pair = unitFor(key)
  if (!pair) return sources.get(key)
  for (const field of pair.keys) if (sources.has(field)) return sources.get(field)
}
export function withValues(w: Workflow, host: Block) {
  const fields = providers(w, host)
  if (!fields.size) return host.params
  const p: Params = { ...host.params }
  for (const key of providedKeys(fields)) delete p[key]
  for (const [key, n] of fields) p[key] = n.params[key]
  return p
}
export function bindingIssue(
  w: Workflow,
  src: Block,
  dst: Block,
  specs: Record<string, Spec>,
  fields: Record<string, Field>,
) {
  const keys = Object.keys(src.params),
    k = keys[0],
    f = fields[k]
  if (keys.length !== 1 || !f || !shareable(k, f) || !acceptsField(dst.kind, k, f.owner, specs[dst.kind]))
    return tx('请选择可以接收此参数的节点')
  if (dst.kind === 'slider' && !sliderEnabled(k, dst.params))
    return tx('请先将 Slider LoRA 的训练来源切换到文本方向')
  if (grouped(w, dst) && groupScope.includes(k)) return tx('请将训练范围接到分层训练策略')
  if (providerFor(providers(w, dst), k)) return tx('{0} 已接入共享参数', unitFor(k)?.label ?? k)
  for (const edge of branchIndex(w).incoming.get(dst.id) ?? [])
    if (specs[edge.port]?.module?.fields.includes(k)) return tx('请将共享参数接入已拆分的组件')
}
