import { tx } from '../i18n/core.ts'
import { display, label } from '../flow/labels.ts'
import type { Progress, Run, Snapshot } from './protocol.ts'

export interface Experiment {
  row: Run
  snapshot: Snapshot
  points: Progress[]
  validation?: Progress[]
}
export function comparisonIssues(x: Experiment, y: Experiment) {
  const notes: string[] = []
  if (x.row.id === y.row.id) notes.push(tx('两侧选择了同一次运行'))
  if (x.snapshot.engine !== y.snapshot.engine) notes.push(tx('训练引擎版本不同'))
  if (!x.snapshot.model_digest || !y.snapshot.model_digest) notes.push(tx('至少一侧缺少底模内容校验记录'))
  else if (x.snapshot.model_digest !== y.snapshot.model_digest) notes.push(tx('底模文件或版本不同'))
  if ((x.snapshot.initialization_digest ?? null) !== (y.snapshot.initialization_digest ?? null))
    notes.push(tx('初始权重、保存点或通道校准文件不同'))
  if (x.snapshot.input_digest !== y.snapshot.input_digest)
    notes.push(tx('图片、文本标签、预处理或划分不同'))
  if (x.snapshot.config.training?.seed !== y.snapshot.config.training?.seed) notes.push(tx('训练种子不同'))
  if (
    [x, y].some(
      (s) => String(s.snapshot.config.runtime?.compute_mode ?? 'deterministic') !== 'deterministic',
    )
  )
    notes.push(tx('启用了加速模式，相同种子也可能出现数值差异'))
  const a = (x.validation ?? x.points).findLast((p) => p.validation_id)?.validation_id
  const b = (y.validation ?? y.points).findLast((p) => p.validation_id)?.validation_id
  if (a && b && a !== b) notes.push(tx('验证图片、噪声或计算条件不同，验证损失不可直接比较'))
  if (!!a !== !!b) notes.push(tx('只有一侧记录了验证损失'))
  if (x.row.start_step !== y.row.start_step) notes.push(tx('起始步数不同'))
  return notes
}

// Use numeric row indexes for group and subset overrides. Keep scalar lists together.
function settings(snapshot: Snapshot) {
  const entries = new Map<string, unknown>()
  function collect(key: string, value: unknown) {
    if (key === 'output' || key === 'schema_version' || key === 'runtime.cache_dir') return
    if (
      value &&
      typeof value === 'object' &&
      (!Array.isArray(value) || value.some((v) => v && typeof v === 'object'))
    ) {
      for (const [name, item] of Object.entries(value)) collect(key ? key + '.' + name : name, item)
    } else entries.set(key, value)
  }
  collect('', snapshot.config)
  return entries
}
export function parameterRows(a: Snapshot, b: Snapshot) {
  const x = settings(a),
    y = settings(b)
  const keys = new Set([...x.keys(), ...y.keys()])
  return [...keys]
    .sort((a, b) => a.localeCompare(b, 'en', { numeric: true }))
    .map((key) => {
      const left = x.get(key),
        right = y.get(key)
      const title = label(key)
      return {
        key,
        title,
        left: pretty(left),
        right: pretty(right),
        diff: JSON.stringify(left) !== JSON.stringify(right),
      }
    })
}

const pretty = (v: unknown): string => {
  if (v === undefined || v === null || v === '') return '—'
  if (Array.isArray(v)) return v.length ? v.map(pretty).join(', ') : '[]'
  if (typeof v === 'string' && (/^[a-z]:[\\/]/i.test(v) || v.startsWith('/') || v.startsWith('\\\\')))
    return '…/' + v.split(/[\\/]/).filter(Boolean).at(-1)
  return display(v)
}

export function summary(exp: Experiment) {
  const { row, points } = exp
  const last = points.at(-1) ?? row.progress,
    val = (exp.validation ?? points).findLast((p) => p.validation_loss != null)
  const stats = row.result?.metrics
  const toText = (v?: number) => (v == null ? '—' : Number(v.toPrecision(6)).toString())
  const best = val?.best_validation_loss ?? stats?.best_validation_loss
  const bestStep = val?.best_validation_step ?? stats?.best_validation_step
  const updated = stats?.updated ?? (last && last.step - row.start_step)
  const speed = stats?.update_seconds && updated ? updated / stats.update_seconds : undefined
  const throughput =
    stats?.update_seconds && stats.trained_examples
      ? stats.trained_examples / stats.update_seconds
      : undefined
  return [
    [tx('更新步数'), (last?.step ?? row.start_step) + ' / ' + (row.plan.total_steps || '—')],
    [tx('轮次'), (last?.epoch ?? '—') + ' / ' + (row.plan.total_epochs || '—')],
    [tx('最近训练损失'), toText(last?.loss)],
    [tx('最近验证损失'), toText(val?.validation_loss ?? stats?.validation_loss)],
    [tx('本次最低验证损失'), best != null ? tx('{0} · 第 {1} 步', toText(best), bestStep) : '—'],
    [tx('最近梯度范数'), toText(last?.grad_norm)],
    [tx('最近速度（it/s）'), toText(last?.it_per_sec)],
    [tx('平均速度（it/s）'), toText(speed)],
    [tx('样本吞吐（样本/s）'), toText(throughput)],
    [
      tx('峰值已分配显存（GiB）'),
      stats?.peak_allocated_mib ? (stats.peak_allocated_mib / 1024).toFixed(2) : '—',
    ],
    [
      tx('峰值已保留显存（GiB）'),
      stats?.peak_reserved_mib ? (stats.peak_reserved_mib / 1024).toFixed(2) : '—',
    ],
  ]
}
