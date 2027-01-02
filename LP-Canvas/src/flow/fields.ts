import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { inherits } from './groupValues'
import { canFollowPolicy, followsPolicy, mayPlanBF16 } from './acceleration'
import { checkpointChange, checkpointKey, hasCheckpointMode } from './checkpointMode'
import {
  isSize,
  mpKey,
  multiKey,
  parseResolutions,
  sizeKey,
  sizeChange,
  validMP,
  type SizeKey,
} from './size'
import {
  durationChange,
  durationConflict,
  durationKey,
  durationValue,
  isDuration,
  type DurationKey,
} from './duration'
import { branchIndex } from './branches'
import { changeStageEnd, switchDataUnits } from './dataStages'
import { isStageEnd, stageEnds, type StageEnd } from './dataStageUnits'
import { intervalState, intervalEdit, intervalChange, intervalFor, type IntervalMode } from './intervals'
import { editorDefault, requiredParameter } from './parameterInfo'
import { effective } from './modules'
import { isWarmup, warmupChange, warmupConflict, warmupKey, warmupValue, type WarmupKey } from './warmup'
import { isMixture, mixtureChange, type MixtureKey } from './mixture'
import { providers } from './valueLinks'
import { sliderMode, textOptions } from './slider'
import { updateMode } from './conditional'
export { enabled } from './conditional'
import type { Block, Field, Value, PromptList } from './types'
import type { PromptCell } from './pages'
import { promptKey } from './promptRows'
import { clearRejection, rejectField, rejection, rememberIssue } from './fieldIssues'
import { changeModel, updateOptimizerPart } from './modelSwitch'
import {
  algorithmField,
  algorithmValue,
  changeAlgorithm,
  plusKey,
  plusChange,
  nextPlusRatio,
} from './adapterMode'
import { adapterKey, branchCatalog, modelKey, resetOverride } from './graph'
import { activePage, doc, edit, patch, readonly } from './editor'
import { trackDraftInput } from './draftInput'
import { snapshot, notify, specs } from '../client'

export { clearRejection, rejectField, rejection } from './fieldIssues'
export function catalogFor(n: Block) {
  return branchCatalog(doc.value, n, snapshot.value)
}
export function fieldsFor(n: Block) {
  return catalogFor(n).fields
}
export function shortKey(n: Block, key: string) {
  if (key === 'rank' || key === 'alpha') return String(n.params[adapterKey] ?? 'lora') + '.' + key
  return key
}
export function switchMixture(n: Block, key: MixtureKey) {
  const live = branchIndex(doc.value).byId.get(n.id)
  if (readonly.value || !live || live.kind !== 'subset' || !fieldsFor(live)[key]) return
  const draft = Number(live.inactive?.[key])
  patch(n.id, mixtureChange(live, key, draft > 0 ? draft : 1))
}
export function switchDuration(n: Block, key: DurationKey) {
  const live = branchIndex(doc.value).byId.get(n.id)
  if (readonly.value || !live || (!durationConflict(live.params) && durationKey(live.params) === key))
    return
  const fields = fieldsFor(live)
  if (fields[key]) patch(n.id, durationChange(live, key, fields, durationValue(live, key, fields)))
}
export function switchStageUnit(n: Block, unit: StageEnd) {
  const live = branchIndex(doc.value).byId.get(n.id)
  if (readonly.value || !live || !fieldsFor(live)[unit]) return
  try {
    const change = switchDataUnits(doc.value, live, unit)
    if (!change) return
    for (const [i, stage] of change.nodes.entries())
      if (stage !== doc.value.nodes[i]) for (const key of stageEnds) clearRejection(stage, key)
    edit(change)
  } catch (error) {
    notify(error)
  }
}
export function switchSize(n: Block, next: SizeKey) {
  // A blur may have just committed a new value before the mode button's click.
  const live = branchIndex(doc.value).byId.get(n.id)
  if (readonly.value || !live || sizeKey(live.params) === next) return
  try {
    patch(n.id, sizeChange(live, next, fieldsFor(live)))
  } catch (error) {
    notify(error)
  }
}
export function switchWarmup(n: Block, key: WarmupKey) {
  const live = branchIndex(doc.value).byId.get(n.id)
  if (readonly.value || !live || (!warmupConflict(live.params) && warmupKey(live.params) === key)) return
  const fields = fieldsFor(live)
  if (fields[key]) patch(n.id, warmupChange(live, key, fields, warmupValue(live, key, fields)))
}
export function switchInterval(n: Block, mode: IntervalMode) {
  const live = branchIndex(doc.value).byId.get(n.id)
  if (readonly.value || !live || live.kind !== n.kind) return
  const fields = fieldsFor(live)
  const state = intervalState(live, fields, providers(doc.value, live))
  if (state && state.mode !== mode) patch(live.id, intervalChange(live, state, mode, fields))
}
export function togglePlus(source: Block) {
  const live = branchIndex(doc.value).byId.get(source.id)
  if (live && live.kind === source.kind) setField(live, plusKey, nextPlusRatio(live))
}
export function setField(source: Block, key: string, value?: Value) {
  // A blur and click may update two fields of this node in one event turn.
  const n = branchIndex(doc.value).byId.get(source.id)
  if (readonly.value || !n || n.kind !== source.kind || n.version !== source.version) return
  if (
    key === 'data.directory' &&
    n.params[key] &&
    n.params[key] !== value &&
    !n.params['data.mask_directory'] &&
    effective(doc.value, n)['data.mask_directory']
  ) {
    notify(tx('图像增强节点仍关联旧图片的独立蒙版。请先解除蒙版绑定，再切换数据目录。'))
    return
  }
  if (n.kind === 'slider' && key === sliderMode && value !== 'text') {
    const linked = providers(doc.value, n)
    if (textOptions.some((field) => linked.has(field))) {
      notify(tx('请先断开文本方向专用的共享参数，再切换到配对图片'))
      return
    }
  }
  clearRejection(n, key)
  if (isStageEnd(key) && n.kind === 'data_stage') {
    try {
      const { nodes, shifted } = changeStageEnd(
        doc.value,
        n,
        key,
        Number(value ?? fieldsFor(n)[key].default),
      )
      if (edit({ nodes }) && shifted)
        notify(tx('已顺延后续 {0} 个阶段的终点，保持数据集顺序。可撤销。', shifted))
    } catch (error) {
      if (value !== undefined) throw error
      notify(error)
    }
    return
  }
  if (isMixture(key)) {
    patch(n.id, mixtureChange(n, key, value))
    return
  }
  if (isDuration(key)) {
    patch(n.id, durationChange(n, key, fieldsFor(n), value))
    return
  }
  if (isSize(key)) {
    patch(n.id, sizeChange(n, key, fieldsFor(n), value))
    return
  }
  if (isWarmup(key)) {
    patch(n.id, warmupChange(n, key, fieldsFor(n), value))
    return
  }
  if (intervalFor(key)) {
    const state = intervalState(n, fieldsFor(n), providers(doc.value, n))
    if (state && (state.steps === key || state.epochs === key)) {
      patch(n.id, intervalEdit(n, state, key, value))
      return
    }
  }
  if (key === checkpointKey && hasCheckpointMode(n, key, fieldsFor(n))) {
    patch(n.id, checkpointChange(n, value))
    return
  }
  const params = { ...n.params }
  value ??= resetOverride(key)
  if (key === plusKey) {
    patch(n.id, plusChange(n, value))
    return
  }
  if (algorithmField(n, key)) {
    const choice = typeof value === 'string' ? value : value ? 'dora' : 'lora'
    try {
      const nodes = changeAlgorithm(doc.value, n, choice)
      if (nodes !== doc.value.nodes) edit({ nodes })
    } catch (error) {
      notify(error)
    }
    return
  }
  if (n.kind === 'value') {
    const f = fieldsFor(n)[key]
    if (!f) return
    patch(n.id, { params: { [key]: value ?? f.default } })
    return
  }
  if (key === modelKey) {
    const base = String(editorDefault(key, fieldsFor(n)[key]))
    const prev = String(params[key] ?? base),
      next = String(value ?? base)
    if (prev === next) return
    edit({ nodes: changeModel(doc.value, n, next, snapshot.value) })
    return
  }
  // Default only the first directory picked in an unbound dataset. A supplied
  // value, a linked option or an already configured directory takes priority.
  if (
    n.kind === 'subset' &&
    key === 'data.directory' &&
    value &&
    !params[key] &&
    !('data.recursive' in params) &&
    !providers(doc.value, n).has('data.recursive')
  )
    params['data.recursive'] = true
  const followMode = key === 'runtime.compute_mode' && !value
  if (followMode) delete params[key]
  const planned = (followMode || key === 'runtime.kernel_mode') && mayPlanBF16(doc.value, n, params)
  const next = updateMode(params, n.inactive, key, value, n.kind, fieldsFor(n), planned)
  if (n.kind === 'optimizer' && key === 'training.optimizer') {
    const child = updateOptimizerPart(doc.value, n, next.params, fieldsFor(n))
    if (child) {
      edit({
        nodes: doc.value.nodes.map((it) =>
          it.id === child.id ? child : it.id === n.id ? { ...it, ...next } : it,
        ),
      })
      return
    }
  }
  if (n.origin && key === 'resume.' + n.kind && params[key] !== next.params[key])
    patch(n.id, { ...next, origin: undefined })
  else if (n.dataset_id && key === 'data.directory' && params[key] !== next.params[key])
    patch(n.id, { ...next, dataset_id: undefined })
  else patch(n.id, next)
}
// A list edit replaces the array and retires its stale errors in historyFlags.
// Carry forward only the dimensions that still belong to a surviving row.
export function setPromptList(n: Block, list: PromptList, remap = (row: number) => row) {
  if (readonly.value) return
  const issues = [...activePage.value.rejected.values()].filter(
    (issue) => issue.node === n.id && issue.key === promptKey,
  )
  setField(n, promptKey, list)
  if (branchIndex(doc.value).byId.get(n.id)?.params[promptKey] !== list) return
  for (const issue of issues) {
    if (!issue.part) continue
    const row = remap(issue.part.row)
    if (row >= 0 && row < list.length)
      rememberIssue({ ...issue, previous: list, part: { ...issue.part, row } })
  }
}
export function parsed(text: string, f: Field, key: string): Value | undefined {
  if (key === multiKey) return parseResolutions(text, f)
  if (isDuration(key) && (!text.trim() || !Number.isSafeInteger(Number(text)) || Number(text) < 1))
    throw Error(tx('训练总量必须是大于 0 的整数'))
  if (!text && isSize(key)) throw Error(tx('请填写{0}', key === mpKey ? tx('有效的 MP 值') : tx('分辨率')))
  if (!text) return undefined
  if (f.type === 'int' || f.type === 'float') {
    const value = Number(text)
    if (!Number.isFinite(value)) throw Error(tx('请输入有效数字'))
    if (f.type === 'int' && !Number.isSafeInteger(value)) throw Error(tx('该参数必须是整数'))
    if (f.minimum !== null && value < f.minimum) throw Error(tx('最小值为 {0}', f.minimum))
    if (f.maximum !== null && value > f.maximum) throw Error(tx('最大值为 {0}', f.maximum))
    if (f.multiple_of && value % f.multiple_of !== 0) throw Error(tx('请输入 {0} 的倍数', f.multiple_of))
    if (key === mpKey && !validMP(value)) throw Error(tx('MP 最多保留 6 位小数'))
    if (key === 'data.validation_split' && value >= 1) throw Error(tx('验证集比例必须小于 1'))
    return value
  }
  return text
}

// Use one editing contract on the canvas, in the inspector and in both forms.
// Native IME composition and multi-line line breaks always take priority.
export function editorText(value: Value, key: string) {
  if (key === multiKey && Array.isArray(value)) return value.join(' ')
  return Array.isArray(value) ? value.join('\n') : String(value ?? '')
}
export function fieldInput(e: Event, n: Block, key: string, previous: Value, part?: PromptCell) {
  trackDraftInput(e)
  // Re-entering the original value does not fire a native change on blur.
  const control = e.target as HTMLInputElement | HTMLTextAreaElement
  if (rejection(n, key, part) && control.validity.valid && control.value === editorText(previous, key))
    clearRejection(n, key, part)
}
export function fieldKeydown(e: KeyboardEvent, n: Block, key: string, previous: Value, part?: PromptCell) {
  if (e.isComposing) return
  const control = e.currentTarget as HTMLInputElement | HTMLTextAreaElement
  if (e.key === 'Escape') {
    clearRejection(n, key, part)
    control.value = editorText(previous, key)
  } else if (e.key !== 'Enter' || (control.tagName === 'TEXTAREA' && !e.ctrlKey && !e.metaKey)) return
  e.preventDefault()
  control.blur()
}
export function commitField(n: Block, key: string, e: Event) {
  const input = e.target as HTMLInputElement
  if (algorithmField(n, key)) {
    setField(n, key, input.value)
    // A linked field may prevent this change without scheduling a re-render.
    const current = branchIndex(doc.value).byId.get(n.id)
    if (current) input.value = algorithmValue(effective(doc.value, current))
    return
  }
  const f = fieldsFor(n)[key]
  if (canFollowPolicy(n, key, doc.value) && !input.value) return setField(n, key)
  const previous = followsPolicy(n, key, doc.value)
    ? ''
    : (n.params[key] ?? (inherits(n, key) ? '' : f.default))
  try {
    if (input.validity.badInput || (input.validity.stepMismatch && !f.multiple_of))
      throw Error(tx('请输入有效数字'))
    let v = parsed(input.value, f, key)
    if (key === multiKey && Array.isArray(v)) {
      input.value = editorText(v, key)
    } else if (f.type === 'list') {
      const lines = input.value.split('\n').filter((s) => s.trim())
      if (key.endsWith('.blocks') && lines.some((line) => !Number.isSafeInteger(Number(line))))
        throw Error(tx('请每行填写一个整数层号'))
      v = lines.length ? (key.endsWith('.blocks') ? lines.map(Number) : lines) : undefined
    }
    if (
      (v === undefined || (typeof v === 'string' && !v.trim())) &&
      requiredParameter(n.kind, key, f, effective(doc.value, n, specs.value))
    )
      throw Error(tx('请填写必填参数'))
    // A correction to the original display, including an inherited default,
    // must not create an override or discard redo history.
    if (v === n.params[key] || input.value === editorText(previous, key)) return clearRejection(n, key)
    setField(n, key, v)
  } catch (err) {
    const issue = errorMessage(err)
    rejectField(n, key, issue, input.value)
    input.value = editorText(previous, key)
  }
}
