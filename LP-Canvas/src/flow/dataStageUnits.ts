import { tx } from '../i18n/core.ts'
import type { Block, Params } from './types.ts'

export const endStep = 'data.end_step'
export const endEpoch = 'data.end_epoch'
export const stageEnds = [endStep, endEpoch] as const
export type StageEnd = (typeof stageEnds)[number]
export const isStageEnd = (key: string): key is StageEnd => key === endStep || key === endEpoch
export const stageEndKey = (params: Params): StageEnd =>
  Object.hasOwn(params, endEpoch) ? endEpoch : endStep
export const stageLimit = (unit: StageEnd) => (unit === endEpoch ? 1_000_000 : 100_000_000)
export const stageDefault = (unit: StageEnd) => (unit === endEpoch ? 1 : 1000)
export const stageUnitTitle = () => tx('数据集排布单位')
export const unitChoices = (epochs: boolean) =>
  [
    { key: endStep, label: tx('步数'), name: tx('按步数设置') },
    { key: endEpoch, label: tx('轮次'), name: tx('按轮次设置'), disabled: !epochs },
  ] as const

export function stageValue(stage: Block, unit: StageEnd, value: number) {
  const other = unit === endStep ? endEpoch : endStep
  const params = { ...stage.params, [unit]: value }
  const inactive = { ...stage.inactive }
  if (stage.params[other] !== undefined) inactive[other] = stage.params[other]
  delete params[other]
  delete inactive[unit]
  return { ...stage, params, inactive }
}
