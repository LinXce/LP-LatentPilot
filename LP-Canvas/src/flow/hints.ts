import type { Block, Field, Spec, Workflow } from './types.ts'
import { providers, shareable, grouped, groupScope } from './valueLinks.ts'
import { branchIndex, users } from './branches.ts'
import { acceptsField, effective, parts } from './modules.ts'

export type Hint = { message: string; field?: string; port?: string }
export function hints(w: Workflow, n: Block, spec: Spec | undefined, fields: Record<string, Field>) {
  const items: Hint[] = []
  if (!spec || spec.version !== n.version) return [{ message: '未知节点或版本，保留原始内容' }] as Hint[]
  const attached = branchIndex(w).incoming.get(n.id) ?? []
  for (const s of spec.inputs) {
    const incoming = attached.filter((e) => e.port === s.id)
    if (s.required && !incoming.length) items.push({ message: '请连接' + s.label, port: s.id })
    if (!s.many && incoming.length > 1) items.push({ message: s.label + '只能有一个来源', port: s.id })
    if (incoming.some((e) => !s.types.includes(e.out)))
      items.push({ message: s.label + '类型不匹配', port: s.id })
  }
  if (attached.some((e) => !spec.inputs.some((p) => p.id === e.port)))
    items.push({ message: '未知输入端口' })
  const p = effective(w, n)
  if (n.kind === 'value' && Object.keys(n.params).length !== 1)
    items.push({ message: '请选择一个共享参数' })
  if (n.kind === 'value' && Object.keys(n.params).some((k) => !fields[k] || !shareable(k, fields[k])))
    items.push({ message: '此参数不能共享' })
  if (['adapter', 'layers', 'new_lora', 'layer_group'].includes(n.kind)) {
    const a = String(p['components.adapter'] ?? 'lora')
    if (p[a + '.targets'] === 'custom' && !p[a + '.projections']?.toString())
      items.push({ field: a + '.projections', message: '自定义目标至少选择一个投影' })
  }
  if (
    ['new_lora', 'adapter'].includes(n.kind) &&
    (!p['lora.down_init'] || p['lora.down_init'] === 'kaiming') &&
    (Number(p['lora.svd_drop_loud']) > 0 || p['lora.channel_mean'] || p['lora.channel_stats'])
  )
    items.push({ field: 'lora.down_init', message: '使用通道校准时请选择 SVD 初始化' })
  function missing(field: string, message: string) {
    if (!p[field]) items.push({ field, message })
  }
  if (
    n.kind === 'model' &&
    !['root', 'transformer', 'text_encoder', 'tokenizer', 'vae'].some((k) => p['model.' + k]) &&
    !p['model.search_dirs']?.toString()
  )
    missing('model.root', '请选择管线或本机模型分件')
  if (n.kind === 'output') missing('output.parent', '请选择输出位置')
  if (n.kind === 'subset') {
    missing('data.directory', '请选择数据目录')
  }
  if (n.kind === 'caption' || n.kind === 'subset') {
    if (p['data.caption_format'] === 'fixed' && !String(p['data.fixed_caption'] ?? '').trim())
      items.push({ field: 'data.fixed_caption', message: '固定字幕不能为空' })
    if (p['data.caption_format'] === 'layout_json')
      for (const k of ['prefix', 'suffix', 'flip'])
        if (p['data.' + k]) items.push({ field: 'data.' + k, message: '布局字幕不支持前后缀或水平翻转' })
  }
  if (n.kind === 'state') missing('resume.state', '请选择完整保存点')
  if (n.kind === 'weights') missing('resume.weights', '请选择初始化权重')
  if (n.kind === 'sample') {
    const timing = p['sample.at_start'] || p['sample.every_steps'] || p['sample.every_epochs']
    const prompts = p['sample.prompts']
    if (Array.isArray(prompts) && prompts.length) {
      if (prompts.some((line) => !String(line).trim()))
        items.push({ field: 'sample.prompts', message: '采样提示词不能为空行' })
      if (!timing && p['sample.at_end'] === false)
        items.push({ field: 'sample.at_end', message: '请指定至少一种采样时机' })
    } else if (timing) items.push({ field: 'sample.prompts', message: '请填写采样提示词' })
    if (p['sample.use_ema'] && users(w, n.id).some((t) => !effective(w, t)['training.ema_window']))
      items.push({ field: 'sample.use_ema', message: '部分分支未启用 EMA' })
  }
  if (p['lokr.factor'] === 1) items.push({ field: 'lokr.factor', message: 'LoKr 分解因子不能为 1' })
  if (p['lokr.rank'] === 0 && p['lokr.alpha'])
    items.push({ field: 'lokr.alpha', message: '完整第二矩阵需要 Alpha 为 0' })
  const bound = new Set([
    ...providers(w, n).keys(),
    ...(grouped(w, n) ? groupScope : []),
    ...parts(w, n).flatMap((p) => (p.source ? p.fields : [])),
  ])
  for (const [key, value] of Object.entries(n.params)) {
    if (bound.has(key)) continue
    const f = fields[key]
    if (!f || !acceptsField(n.kind, key, f.owner, spec))
      items.push({ field: key, message: '当前组合不支持 ' + key })
    else if (
      typeof value === 'number' &&
      ((f.minimum !== null && value < f.minimum) ||
        (f.maximum !== null && value > f.maximum) ||
        (f.multiple_of && value % f.multiple_of) ||
        (f.type === 'int' && !Number.isInteger(value)))
    )
      items.push({ field: key, message: key + ' 超出范围' })
    else if (f.choices.length && !f.choices.includes(value as string | number | boolean))
      items.push({ field: key, message: key + ' 选项无效' })
  }
  return items
}
