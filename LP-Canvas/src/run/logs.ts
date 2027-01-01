import { stages, statuses, type EventRow } from './protocol'
const kinds: Record<string, string> = {
  training: '开始训练',
  prepared: '输入已就绪',
  progress: '更新',
  saving: '保存中',
  checkpoint: '保存点',
  export: '权重',
  stopped: '收到停止响应',
  completed: '训练结束',
  sample_progress: '采样',
  sample_error: '采样失败',
  sample: '已出图',
  stage: '阶段',
  model_verified: '校验模型',
  cache: '编码',
  cache_scan: '扫描缓存',
  warning: '提示',
  error: '错误',
  tokens: '文本长度',
  memory_plan: '显存计划',
  model_plan: '模型计划',
  download: '下载',
}
export function eventText(e: EventRow) {
  if (e.event === 'status' && e.status) return statuses[e.status] + (e.stage ? ' · ' + stages[e.stage] : '')
  if (e.event === 'cache')
    return stages[e.stage!] + ' ' + e.items + ' / ' + e.total + ' · 共享命中 ' + e.shared_hits
  if (e.event === 'validating') return '第 ' + e.step + ' 步验证 ' + e.completed + ' / ' + e.total
  if (e.event === 'calibrating') return '通道校准 ' + e.completed + ' / ' + e.total
  if (e.event === 'initializing') return 'SVD 初始化 ' + e.completed + ' / ' + e.total
  if (e.event === 'sample_progress')
    return '第 ' + e.step + ' 步 · 采样 ' + e.iteration + ' / ' + e.iterations
  if (e.event === 'stage') return stages[e.stage!] + (String(e.status) === 'completed' ? ' 完成' : ' 开始')
  if (e.event === 'progress') {
    const p = e as EventRow & { loss: number; lr: number; epoch: number; it_per_sec: number }
    return (
      '第 ' +
      p.epoch +
      ' 轮 · 第 ' +
      p.step +
      ' 步 · loss ' +
      p.loss.toPrecision(6) +
      ' · lr ' +
      p.lr.toPrecision(4) +
      ' · ' +
      p.it_per_sec +
      ' it/s'
    )
  }
  const { event, seq, time, ...more } = e
  return (kinds[event] || event) + '　' + (e.message || JSON.stringify(more))
}
