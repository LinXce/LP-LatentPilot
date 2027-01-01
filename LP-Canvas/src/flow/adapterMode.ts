import { fieldAdapter } from './methods.ts'
import { tx } from '../i18n/core.ts'
import { adapterKey, selection } from './graph.ts'
import { changeAdapter } from './modelSwitch.ts'
import { updateMode } from './conditional.ts'
import { providers, withValues } from './valueLinks.ts'
import type { Block, Field, Params, Snapshot, Value, Workflow } from './types.ts'

export const doraKey = 'lora.dora'
export const magnitudeKey = 'lora.dora_lr_ratio'
export const plusKey = 'lora.up_lr_ratio'
export const plusEnabled = (ratio: unknown): ratio is number => typeof ratio === 'number' && ratio !== 1

export function loraName(dora: unknown, upRatio: unknown) {
  if (dora) return plusEnabled(upRatio) ? 'DoRA + LoRA+' : 'DoRA'
  return plusEnabled(upRatio) ? 'LoRA+' : 'LoRA'
}

export function algorithmField(node: Block, key: string) {
  return (node.kind === 'adapter' && key === adapterKey) || (node.kind === 'new_lora' && key === doraKey)
}

export function algorithmValue(params: Params) {
  const base = params[adapterKey] ?? 'lora'
  return base === 'lora' && params[doraKey] ? 'dora' : String(base)
}

// DoRA is a UI choice. The native catalog, branch selection and saved graphs
// keep using the LoRA component, including on the grouped LoRA node.
export function algorithmView(w: Workflow, node: Block, field: Field, values: Params, snapshot: Snapshot) {
  const grouped = node.kind === 'new_lora'
  const choices = grouped ? ['lora'] : [...field.choices]
  const lora = choices.indexOf('lora')
  const supportsDoRA =
    grouped || snapshot.catalogs[selection(w, node)[0] + '/lora']?.fields[doraKey]?.type === 'bool'
  const value = algorithmValue(values)
  if (lora >= 0 && !choices.includes('dora') && (supportsDoRA || value === 'dora'))
    choices.splice(lora + 1, 0, 'dora')
  const f: Field = {
    ...field,
    choices,
    type: 'str',
    default: grouped ? 'lora' : field.default,
    editorLabel: tx('微调算法'),
    detail: grouped
      ? 'LoRA 和 DoRA 都可开启 LoRA+。DoRA 还会学习每个输出通道的幅度。要训练 LoKr、LoHa 或 BOFT，请用「微调算法」节点替换「新建 LoRA」。'
      : 'LoRA、DoRA 可启用 LoRA+。LoKr 使用克罗内克积，LoHa 将两组低秩矩阵逐元素相乘，BOFT 分块旋转输出通道。',
  }
  return { f, value }
}

export function changeAlgorithm(w: Workflow, node: Block, choice: string) {
  const grouped = node.kind === 'new_lora'
  if (grouped && choice !== 'lora' && choice !== 'dora') return w.nodes
  if (algorithmValue(withValues(w, node)) === choice) return w.nodes
  const dora = choice === 'dora'
  const method = dora ? 'lora' : choice
  const linked = providers(w, node)
  if (
    (linked.has(doraKey) && !!linked.get(doraKey)!.params[doraKey] !== dora) ||
    (!dora && linked.has(magnitudeKey)) ||
    [...linked.keys()].some((k) => fieldAdapter(k) && fieldAdapter(k) !== method)
  )
    throw Error(tx('算法参数由共享输入提供。请先修改来源或断开相关连线。'))

  // A single undo restores the previous adapter, its operators and its ratios.
  const nodes: Block[] = grouped ? w.nodes : changeAdapter(w, node, method)
  if (method !== 'lora' || linked.has(doraKey)) return nodes
  const current = nodes.find((it) => it.id === node.id)!
  if (Boolean(current.params[doraKey]) === dora) return nodes
  const next = updateMode(current.params, current.inactive, doraKey, dora || undefined, current.kind)
  return nodes.map((it) => (it === current ? { ...it, ...next } : it))
}

// A non-unit ratio is the only source of truth. The parked ratio belongs to
// the local draft and is stripped from engine requests by exchange().
export function plusChange(node: Block, value: Value | undefined) {
  const params = { ...node.params }
  const inactive = { ...node.inactive }
  if (plusEnabled(value)) {
    params[plusKey] = value
    delete inactive[plusKey]
  } else {
    if (plusEnabled(params[plusKey])) inactive[plusKey] = params[plusKey]
    if (node.kind === 'value') params[plusKey] = 1
    else delete params[plusKey]
  }
  return { params, inactive: Object.keys(inactive).length ? inactive : undefined }
}

export function nextPlusRatio(node: Block) {
  if (plusEnabled(node.params[plusKey])) return 1
  const saved = node.inactive?.[plusKey]
  return plusEnabled(saved) ? Number(saved) : 2
}
