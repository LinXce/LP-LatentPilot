import { finished, type Artifact, type Report, type Run } from './protocol.ts'

export type Task = Pick<Run, 'status' | 'plan' | 'error'>
type Files = Pick<Report, 'checkpoints' | 'exports' | 'samples'>
export function resultFiles(files: Files | null | undefined, total: number) {
  let weight: Artifact | undefined
  let resume: Artifact | undefined
  for (const item of files?.exports ?? []) {
    if (!item.id || !item.sha256 || item.inspect_only) continue
    if (!weight || item.step > weight.step || (item.step === weight.step && weight.ema && !item.ema))
      weight = item
  }
  for (const item of files?.checkpoints ?? []) {
    if (!item.id || item.inspect_only || !item.sha256 || item.step >= total) continue
    if (!resume || item.step > resume.step) resume = item
  }
  return { weight, resume }
}
export function fullWeightPath(directory: string, path: string) {
  // Keep the service path opaque. Only format an engine-issued relative path
  // for copying, never open a local path or construct a download URL from it.
  if (!directory || !/^exports\/[^/\\:\0]+\.safetensors$/i.test(path)) return ''
  const separator = directory.includes('\\') ? '\\' : '/'
  return directory.replace(/[\\/]+$/, '') + separator + path.split('/').join(separator)
}
export function runNotice(run: Task, report: Report | undefined, paused: boolean) {
  const status = run.status
  if (status === 'queued')
    return paused
      ? '队列已暂停。点击「继续」恢复出队后，本任务会按顺序启动。'
      : '等待引擎按队列顺序启动，无需重复提交。'
  if (status === 'stopping') return '已请求停止。引擎会在安全边界尽量保存当前进度，请等待核验。'
  if (status === 'verifying') return '正在核验输出文件，完成后可在「产物」中查看。'
  if (status === 'canceled') return '已取消排队，没有开始训练。可从快照复制配置。'
  if (!finished(status)) return ''
  if (status === 'failed' || status === 'interrupted')
    return (
      run.error ||
      (status === 'failed'
        ? '训练失败，请查看末尾日志和运行快照。'
        : '任务中断，请先查看日志和已校验的产物。')
    )
  if (!report) return '正在读取本次训练结果…'
  if (report.issues?.length) return report.issues[0]
  const { weight, resume } = resultFiles(report, run.plan.total_steps)
  if (status === 'stopped' && report.metrics?.disk_guard)
    return (
      '输出盘接近预留值，训练已停止。' +
      (paused ? '队列已暂停，请先腾出空间。' : '') +
      (resume ? '可从第 ' + resume.step + ' 步的完整检查点续训。' : '请先检查输出盘空间。')
    )
  if (status === 'stopped')
    return resume
      ? '已停止。可从第 ' + resume.step + ' 步的完整保存点续训。'
      : '已停止，没有可继续当前计划的完整保存点。'
  if (report.metrics?.sample_errors)
    return '训练已完成，采样失败 ' + report.metrics.sample_errors + ' 次。请查看日志。'
  if (weight) return '第 ' + weight.step + ' 步的' + (weight.ema ? ' EMA ' : '') + '权重已通过校验'
  return '训练已完成，未找到已校验的导出权重。'
}
