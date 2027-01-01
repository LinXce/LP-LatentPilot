import { tx } from '../i18n/core.ts'
import { finished, type Artifact, type Report, type Run } from './protocol.ts'

export type Task = Pick<Run, 'status' | 'plan' | 'error'>
type Files = Pick<Report, 'checkpoints' | 'exports' | 'samples'>
export function folderProblem(report?: Report) {
  switch (report?.file_check?.directory) {
    case 'unavailable':
      return tx('输出目录不可用，请检查原路径或磁盘连接。')
    case 'unconfirmed':
      return tx('无法确认这个目录属于本次训练，请核对原目录和 resolved.json。')
    default:
      return ''
  }
}
export function fileProblem(report?: Report) {
  const info = report?.file_check
  if (!info) return ''
  const folder = folderProblem(report)
  if (folder) return folder
  const counts = [
    info.exports.length && tx('{0} 份权重', info.exports.length),
    info.checkpoints.length && tx('{0} 个检查点', info.checkpoints.length),
    info.samples && tx('{0} 张样图', info.samples),
    info.documents.length && tx('{0} 份配置文件', info.documents.length),
  ].filter(Boolean)
  return counts.length ? tx('{0} 不可用，可能已移动或内容有变化。', counts.join(tx('、'))) : ''
}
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
      ? tx('队列已暂停。点击「继续」恢复出队后，本任务会按顺序启动。')
      : tx('等待引擎按队列顺序启动，无需重复提交。')
  if (status === 'stopping') return tx('已请求停止。引擎会在安全边界尽量保存当前进度，请等待核验。')
  if (status === 'verifying') return tx('正在核验输出文件，完成后可在「产物」中查看。')
  if (status === 'canceled') return tx('已取消排队，没有开始训练。可从快照复制配置。')
  if (!finished(status)) return ''
  if (status === 'failed' || status === 'interrupted')
    return (
      run.error ||
      (status === 'failed'
        ? tx('训练失败，请查看末尾日志和运行快照。')
        : tx('任务中断，请先查看日志和已校验的产物。'))
    )
  if (!report) return tx('正在读取本次训练结果…')
  if (report.issues?.length) return report.issues[0]
  if (folderProblem(report)) return folderProblem(report)
  const { weight, resume } = resultFiles(report, run.plan.total_steps)
  const resumeHint =
    resume &&
    (report.file_check
      ? tx('可从第 {0} 步的检查点续训。', resume.step)
      : tx('训练结束时记录了第 {0} 步的检查点，请到「产物」核对后续训。', resume.step))
  if (status === 'stopped' && report.metrics?.disk_guard)
    return tx(
      '输出盘接近预留值，训练已停止。{0}{1}',
      paused ? tx('队列已暂停，请先腾出空间。') : '',
      resumeHint || tx('请先检查输出盘空间。'),
    )
  if (status === 'stopped')
    return resumeHint ? tx('已停止。{0}', resumeHint) : tx('已停止，没有可继续当前计划的完整保存点。')
  if (report.metrics?.sample_errors)
    return tx('训练已完成，采样失败 {0} 次。请查看日志。', report.metrics.sample_errors)
  if (fileProblem(report)) return fileProblem(report)
  if (weight) return tx('训练结束时已校验第 {0} 步的{1}权重', weight.step, weight.ema ? ' EMA ' : '')
  return tx('训练已完成，未找到已校验的导出权重。')
}
