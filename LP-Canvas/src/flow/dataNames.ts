import type { Snapshot } from './types.ts'

// Translate only metadata from a pre-rename API v1 connection. Keep its actual
// fields, defaults, supported nodes/ports and version. Never visit a user graph.
export function alignDataNames(live: Snapshot, bundled: Snapshot) {
  const nodes = live.capabilities.nodes
  const current = bundled.capabilities.nodes
  if (nodes.subset?.title !== '数据子集' && nodes.caption?.title !== '字幕处理') return
  const previous: Record<string, string> = { caption: '字幕处理', subset: '数据子集', dataset: '数据集' }
  for (const kind of ['caption', 'subset', 'dataset', 'statistics', 'preview']) {
    const spec = nodes[kind]
    if (!spec || spec.version !== current[kind].version) continue
    if (spec.title === previous[kind]) spec.title = current[kind].title
    for (const side of ['inputs', 'outputs'] as const)
      for (const pin of spec[side]) {
        if (
          !['caption', 'subset', 'data'].includes(pin.id) ||
          !['字幕', '子集', '数据子集', '数据集'].includes(pin.label)
        )
          continue
        const updated = current[kind][side].find((p) => p.id === pin.id)
        if (updated) pin.label = updated.label
      }
  }
  for (const [pair, catalog] of Object.entries(live.catalogs)) {
    if (catalog === bundled.catalogs[pair]) continue
    const fields = bundled.catalogs[pair]?.fields
    for (const [key, field] of Object.entries(catalog.fields))
      if (
        fields?.[key] &&
        (/字幕|子集/.test(field.detail) ||
          (key === 'data.resolution' && field.multiple_of === fields[key].multiple_of))
      )
        field.detail = fields[key].detail
  }
}

// Accept previous spellings as search terms without showing them as titles.
export function dataSearchTerm(text: string) {
  return text.replace(/(?:数据)?子集/g, '数据集').replace(/字幕处理|字幕/g, '文本标签')
}

// Match service wording only at the start. An error may end with a path
// containing any of the old terms. Never translate that path or a log.
export function dataIssue(text: string, port?: string) {
  if (port === 'data' && (text === '请连接数据集' || text === '请连接训练数据'))
    return '请连接「数据集处理」的训练数据输出'
  if (!/字幕|子集/.test(text)) return text
  return text
    .replace(/^图片缺少同名 (\.(?:txt|caption|json)) 字幕 /, '图片缺少同名 $1 文本标签文件 ')
    .replace(/^字幕(?=需要使用 UTF-8|文件超过 |为空或含非法字符|输入含非法字符|含非法字符)/, '文本标签')
    .replace(/^请绑定数据子集目录$/, '请在「数据集」中绑定图片目录')
    .replace(/^请连接数据子集$/, '请连接数据集')
    .replace(/^子集 (\d+) · /, '数据集 $1 · ')
    .replace(/^(数据集 \d+ · )?布局字幕含空间信息/, '$1布局 JSON 含空间信息')
    .replace(
      /^data.validation_only 至少保留一个训练子集$/,
      'data.validation_only 至少保留一个用于训练的目录',
    )
    .replace(
      /^data.validation_split 与独立验证子集不能同时使用$/,
      'data.validation_split 与独立验证目录不能同时使用',
    )
    .replace(/^预检后数据、图像或字幕发生变化/, '预检后数据、图像或文本标签发生变化')
    .replace(/^重叠子集重复收录图片 /, '多个目录重复收录图片 ')
}
