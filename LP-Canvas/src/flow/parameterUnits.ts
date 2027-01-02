import { tx } from '../i18n/core.ts'
import { durationKey, durationKeys } from './duration.ts'
import { stageEndKey, stageEnds, stageUnitTitle } from './dataStageUnits.ts'
import { sizeKey, sizeKeys } from './size.ts'
import { warmupKey, warmupKeys } from './warmup.ts'
import type { Params } from './types.ts'
import { startField } from './startMode.ts'
import { mixtureKey, mixtureKeys } from './mixture.ts'

export const units = [
  {
    id: 'dataset-stage',
    key: 'data.stage_range',
    keys: stageEnds,
    get label() {
      return tx('数据集阶段')
    },
    get title() {
      return stageUnitTitle()
    },
    names: ['步数', '轮次'],
    search: '开始步数 结束步数 开始轮次 结束轮次 start step end step start epoch end epoch',
    current: stageEndKey,
  },
  {
    id: 'mixture',
    key: 'data.mixture',
    keys: mixtureKeys,
    get label() {
      return tx('每轮采样')
    },
    get title() {
      return tx('数据集采样方式')
    },
    names: ['重复', '配比'],
    search: '重复次数 采样份数 采样比例 数据集配比',
    current: mixtureKey,
  },
  {
    id: 'duration',
    key: 'training.duration',
    keys: durationKeys,
    get label() {
      return tx('训练总量')
    },
    get title() {
      return tx('训练总量单位')
    },
    names: ['步数', '轮次'],
    search: '训练目标 总轮次 训练轮次 总更新步数 训练步数',
    current: durationKey,
  },
  {
    id: 'size',
    key: 'data.size',
    keys: sizeKeys,
    get label() {
      return tx('尺寸模式')
    },
    get title() {
      return tx('尺寸模式')
    },
    names: ['分辨率', 'MP', '多分辨率'],
    search: '像素上限 分辨率档位 多档',
    current: sizeKey,
  },
  {
    id: 'warmup',
    key: 'training.warmup',
    keys: warmupKeys,
    get label() {
      return tx('学习率预热')
    },
    get title() {
      return tx('预热方式')
    },
    names: ['步数', '比例'],
    search: '预热步数 预热比例 预热方式',
    current: warmupKey,
  },
] as const
export type UnitKey = (typeof units)[number]['keys'][number]
const byKey = new Map<string, (typeof units)[number]>()
for (const unit of units) for (const key of unit.keys) byKey.set(key, unit)
export const unitFor = (key: string) => byKey.get(key)
export const isUnit = (key: string): key is UnitKey => byKey.has(key)
export const activeUnit = (key: string, values: Params) => unitFor(key)?.current(values) ?? key
// Keep focus on the same row when its field changes.
export const parameterSlot = (key: string) =>
  startField(key) ? 'resume.start' : (unitFor(key)?.key ?? key)
export const unitSearch = (key: string, query: string) => {
  if (startField(key))
    return tx('训练起点 完整续训 完整保存点 权重初始化 初始权重 resume.state resume.weights')
      .toLowerCase()
      .includes(query)
  const u = unitFor(key)
  return (
    !!u &&
    [u.label, u.search, ...u.keys, ...u.names, ...u.names.map((n) => tx(n))]
      .join(' ')
      .toLowerCase()
      .includes(query)
  )
}
