import type { Block, Field, Spec, Workflow, Params } from './types.ts'
import { branchIndex } from './branches.ts'
import { isSize, mpKey, resolutionKey, sizeKeys } from './size.ts'
import { durationKeys, epochs, isDuration, steps } from './duration.ts'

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
    !['data.subsets', 'lora.groups', 'model.search_dirs', 'output.name'].includes(key) &&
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
// Size and training duration each own one slot regardless of unit. Keep the source map
// one-to-one so that moving a connection never duplicates an edge.
export function providedKeys(sources: Map<string, Block>) {
  return [...sources.keys()].flatMap((k) =>
    isDuration(k) ? [...durationKeys] : isSize(k) ? [...sizeKeys] : [k],
  )
}
export function providerFor(sources: Map<string, Block>, key: string) {
  if (isDuration(key)) return sources.get(epochs) ?? sources.get(steps)
  return isSize(key) ? (sources.get(mpKey) ?? sources.get(resolutionKey)) : sources.get(key)
}
export function withValues(w: Workflow, host: Block) {
  const fields = providers(w, host)
  if (!fields.size) return host.params
  const p: Params = { ...host.params }
  if (fields.has(steps)) delete p[epochs]
  if (fields.has(epochs)) delete p[steps]
  if (fields.has(mpKey)) delete p[resolutionKey]
  if (fields.has(resolutionKey)) delete p[mpKey]
  for (const [key, n] of fields) p[key] = n.params[key]
  return p
}
export function checkBinding(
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
    throw Error('请选择可以接收此参数的节点')
  if (grouped(w, dst) && groupScope.includes(k)) throw Error('请将训练范围接到分层训练策略')
  if (providerFor(providers(w, dst), k))
    throw Error((isDuration(k) ? '训练总量' : isSize(k) ? '分辨率或 MP' : k) + ' 已接入共享参数')
  for (const edge of branchIndex(w).incoming.get(dst.id) ?? [])
    if (specs[edge.port]?.module?.fields.includes(k)) throw Error('请将共享参数接入已拆分的组件')
}
