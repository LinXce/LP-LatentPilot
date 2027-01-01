import { tx } from '../i18n/core.ts'
import type { Block, Field, Params, Value } from './types.ts'

export const intervals = [
  {
    kind: 'output',
    get title() {
      return tx('权重保存间隔')
    },
    steps: 'training.save_every',
    epochs: 'training.save_every_epochs',
  },
  {
    kind: 'checkpoint',
    get title() {
      return tx('检查点保存间隔')
    },
    steps: 'training.checkpoint_every',
    epochs: 'training.checkpoint_every_epochs',
  },
  {
    kind: 'sample',
    get title() {
      return tx('采样间隔')
    },
    steps: 'sample.every_steps',
    epochs: 'sample.every_epochs',
  },
] as const
type Interval = (typeof intervals)[number]
export type IntervalMode = 'steps' | 'epochs' | 'both'
export type IntervalState = Interval & { mode: IntervalMode; primary: string }
type Fields = Record<string, Field>
type Linked = { has(key: string): boolean }
const byKind = new Map<string, Interval>(intervals.map((pair) => [pair.kind, pair]))
export const hasInterval = (n: Block) => byKind.has(n.kind)
const intervalByField = new Map<string, Interval>()
for (const pair of intervals) {
  intervalByField.set(pair.steps, pair)
  intervalByField.set(pair.epochs, pair)
}
export const intervalFor = (key: string) => intervalByField.get(key)
export function intervalSuffix(key: string, value: Value) {
  if (value === -1) return tx('跟随')
  if (value === 0) return tx('关闭')
  return key === intervalFor(key)?.epochs ? tx('轮') : tx('步')
}

export function intervalState(n: Block, fields: Fields, linked: Linked): IntervalState | undefined {
  const pair = byKind.get(n.kind)
  if (!pair) return
  const { steps, epochs } = pair
  // A shared input belongs to another node. Neither interval can implicitly switch it off.
  if (!fields[steps] || !fields[epochs] || linked.has(steps) || linked.has(epochs)) return
  const a = Number(n.params[steps] ?? fields[steps].default)
  const b = Number(n.params[epochs] ?? fields[epochs].default)
  const preference = n.drafts?.interval?.mode
  // -1 inherits the matching weight trigger and is active. Zero disables it.
  const mode: IntervalMode =
    preference === 'both' || (a !== 0 && b !== 0)
      ? 'both'
      : b !== 0 || (a === 0 && preference === 'epochs')
        ? 'epochs'
        : 'steps'
  return { ...pair, mode, primary: mode === 'epochs' ? epochs : steps }
}

export function intervalKeys(interval: IntervalState, keys: string[]) {
  return keys.flatMap((k) =>
    k === interval.steps
      ? interval.mode === 'both'
        ? [interval.steps, interval.epochs]
        : [interval.primary]
      : k === interval.epochs
        ? []
        : [k],
  )
}
export function intervalVisible(interval: IntervalState | undefined, key: string) {
  return (
    !interval ||
    interval.mode === 'both' ||
    interval.primary === key ||
    (key !== interval.steps && key !== interval.epochs)
  )
}
function restore(n: Block, key: string, f: Field, steps: boolean) {
  const saved = n.inactive?.[key]
  if (
    typeof saved === 'number' &&
    Number.isSafeInteger(saved) &&
    (f.minimum === null || saved >= f.minimum) &&
    (f.maximum === null || saved <= f.maximum)
  )
    return saved
  return Number(f.default) || (steps ? 10 : 1)
}
export function intervalChange(n: Block, state: IntervalState, mode: IntervalMode, fields: Fields) {
  const params = { ...n.params }
  const inactive = { ...n.inactive }
  for (const unit of ['steps', 'epochs'] as const) {
    const key = state[unit],
      field = fields[key]
    const current = Number(params[key] ?? field.default)
    const active = state.mode === 'both' || state.mode === unit
    if (mode !== unit && mode !== 'both') {
      if (active && key in params) inactive[key] = current
      // Omitting a nonzero default would silently reactivate a second interval.
      if (field.default !== 0) params[key] = 0
      else delete params[key]
    } else if (!active || (current === 0 && !(key in params))) {
      params[key] = restore(n, key, field, unit === 'steps')
      delete inactive[key]
    }
  }
  return { params, inactive, drafts: { ...n.drafts, interval: { mode } } }
}

// A zero is editable. Do not make a box disappear on blur when both are shown.
export function intervalEdit(n: Block, state: IntervalState, key: string, value: Value | undefined) {
  const params: Params = { ...n.params }
  if (value === undefined) delete params[key]
  else params[key] = value
  return { params, drafts: { ...n.drafts, interval: { mode: state.mode } } }
}
