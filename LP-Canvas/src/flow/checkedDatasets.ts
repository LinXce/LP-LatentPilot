import { tx } from '../i18n/core.ts'
import type { Check } from './checkReport.ts'
import type { Workflow } from './types.ts'

type Stage = {
  end_step?: number
  end_epoch?: number
  sources: number[]
  resolution?: number
  resolutions?: number[]
  megapixels?: number
  buckets?: boolean
  bucket_step?: number
}

// The run stores paths, not library labels. Resolve names for display only,
// keeping explicit aliases when several local entries point to one folder.
export function checkedDatasets(
  info: Check,
  flow: Workflow | undefined,
  resolve: (ref: string, id?: string) => string,
) {
  const data = info.effective?.data
  const phases = data?.stages as unknown as Stage[] | undefined
  const sets = data?.subsets as unknown as { directory: string }[] | undefined
  const owners = new Map(flow?.nodes.filter((n) => n.kind === 'subset').map((n) => [n.id, n]))
  function title(path: string, key: string) {
    const owner = owners.get(info.sources?.[key] ?? '')
    return (
      resolve(path, owner?.dataset_id) || owner?.label || path.split(/[/\\]/).filter(Boolean).at(-1) || ''
    )
  }
  const names = sets?.length
    ? sets.map((set, i) => title(set.directory, 'data.subsets.' + i + '.directory'))
    : data?.directory
      ? [title(String(data.directory), 'data.directory')]
      : []
  const sourceNames: string[] = []
  let start = 1
  let firstEpoch = 1
  const rows = (phases ?? []).map((phase, i) => {
    const section = info.plan?.data_stages?.[i]
    const size =
      phase.resolutions?.join(' / ') ??
      (phase.megapixels ? phase.megapixels + ' MP' : String(phase.resolution))
    const group = phase.sources.map((index) => names[index - 1] || tx('数据集 {0}', index))
    sourceNames.push(...group)
    const buckets =
      phase.buckets === false
        ? tx('方形裁切')
        : phase.bucket_step
          ? tx('分桶步长 {0} px', phase.bucket_step)
          : tx('自动分桶')
    const row = {
      start: section?.start ?? start,
      end: section?.end ?? phase.end_step,
      ...(phase.end_epoch ? { firstEpoch, lastEpoch: phase.end_epoch } : {}),
      size,
      buckets,
      names: group.join(' · '),
      per: section?.steps_per_epoch,
    }
    if (row.end) start = row.end + 1
    if (phase.end_epoch) firstEpoch = phase.end_epoch + 1
    return row
  })
  return { rows, sourceNames: rows.length ? sourceNames : names }
}
