import { tx } from '../i18n/core.ts'
import { outputNamePart } from './outputNames.ts'
import type { Block, Params, Workflow } from './types.ts'
import type { DirectoryKey } from '../library/subsets.ts'
import { datasetResource } from '../library/subsets.ts'
import { applyPair, applyPreset } from '../library/bindings.ts'
import { selectedItem } from '../library/collections.ts'
import type { Item } from '../library/state.ts'
import { upstream } from './graph.ts'
import { effective } from './modules.ts'
import { providers } from './valueLinks.ts'
import { isTextSlider } from './slider.ts'

export const maxBatchJobs = 16
export type DatasetChoice = { id: string; revision: number; index: number; title: string }

export function batchBranch(w: Workflow) {
  const ids = upstream(w)
  const inputs = w.nodes.filter((n) => ids.has(n.id))
  const output = inputs.filter((n) => n.kind === 'output' && n.version === 1)
  const paired = inputs.some((n) => n.kind === 'slider')
  const slots = inputs.filter((n) => {
    if (n.version !== 1) return false
    if (paired) return n.kind === 'slider' && !isTextSlider(effective(w, n))
    if (n.kind !== 'subset') return false
    const data = effective(w, n)
    return (
      !data['data.validation_only'] &&
      (!data['data.regularization'] || data['data.regularization'] === 'off')
    )
  })
  return { slots, paired, output: output.length === 1 ? output[0] : undefined }
}

export function batchName(output: Block, index: number, title: string) {
  const prefix = outputNamePart(String(output.params['output.name'] ?? ''), 40)
  const number = String(index + 1).padStart(2, '0')
  const name = [prefix, number, outputNamePart(title, 60)].filter(Boolean).join('-')
  return /^(?:con|conin\$|conout\$|prn|aux|nul|(?:com|lpt)[1-9¹²³]) *(?:\.|$)/i.test(name)
    ? '_' + name
    : name
}

export function batchCopy(
  source: Workflow,
  host: string,
  selection: DatasetChoice,
  item: Item,
  index: number,
  directory: DirectoryKey,
) {
  const { slots, paired, output } = batchBranch(source)
  if (!slots.some((n) => n.id === host)) throw Error(tx('请选择当前训练任务中的数据集节点'))
  if (!output) throw Error(tx('请先为本次训练连接一个权重输出节点'))
  if (providers(source, output).has('output.name'))
    throw Error(tx('输出名称由共享参数控制，请先断开对应连线'))
  if (
    item.kind !== 'dataset' ||
    item.id !== selection.id ||
    item.revision !== selection.revision ||
    !!item.collection?.paired !== paired
  )
    throw Error(tx('数据集已更改，请重新选择'))
  const entry = paired ? item : selectedItem(item, selection.index)
  if (entry.issues.length) throw Error(entry.issues[0].message || tx('请重新选择有效的数据目录'))
  const changed = paired
    ? applyPair(source, item.collection!, host)
    : applyPreset(source, 'dataset', datasetResource(entry.payload as Params), host, false, directory)
  const name = batchName(output, index, selection.title)
  const nodes = changed.nodes.map((n) =>
    n.id === output.id
      ? { ...n, params: { ...n.params, 'output.name': name } }
      : !paired && n.id === host
        ? { ...n, dataset_id: selection.id }
        : n,
  )
  return { ...source, nodes, edges: changed.edges }
}
