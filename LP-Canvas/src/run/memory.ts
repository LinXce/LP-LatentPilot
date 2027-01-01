import { tx, messageMap } from '../i18n/core.ts'
const stages = messageMap({
  latents: '图像编码',
  text: '文本编码',
  setup: '加载初始化',
  train: '参数更新',
  validation: '验证',
  sample: '采样',
  save: '保存',
})
const valid = (n?: number): n is number => typeof n === 'number' && Number.isFinite(n) && n > 0

export function stageMemory(stats?: Record<string, number>, expected?: Record<string, number>) {
  return Object.entries(stages).flatMap(([key, label]) => {
    const reserved = expected?.[key] ?? stats?.[`phase_${key}_reserved_mib`]
    const allocated = stats?.[`phase_${key}_allocated_mib`]
    if (!valid(reserved)) return []
    if (!expected && (!valid(allocated) || allocated > reserved)) return []
    return [{ key, label, allocated, reserved }]
  })
}

export function highestMemory(rows: ReturnType<typeof stageMemory>) {
  if (!rows.length) return
  const reserved = Math.max(...rows.map((r) => r.reserved))
  return { reserved, labels: rows.filter((r) => r.reserved === reserved).map((r) => r.label) }
}

export function updateAlerts(s: Record<string, number>) {
  const alerts: string[] = []
  if (s.zero_grad_streak >= 3)
    alerts.push(tx('曾连续 {0} 步梯度为零。请核对训练层、损失倍率、蒙版和数据。', s.zero_grad_streak))
  if (s.unchanged_streak >= 3)
    alerts.push(
      tx('曾连续 {0} 步有梯度，但抽查的参数未变化。请检查学习率、分层倍率和训练精度。', s.unchanged_streak),
    )
  return alerts
}
