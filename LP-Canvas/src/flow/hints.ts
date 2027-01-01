import type { Block, Field, Spec, Workflow } from './types.ts'
import { mpKey, resolutionKey, validMP } from './size.ts'
import { durationConflict, epochs, steps } from './duration.ts'
import { warmupConflict, warmupSteps, warmupRatio } from './warmup.ts'
import { providers, providedKeys, shareable, grouped, groupScope } from './valueLinks.ts'
import { modelProfile } from './layers.ts'
import { layerPlan } from './layerPlan.ts'
import { promptError, promptList } from './promptRows.ts'
import { branchIndex, users } from './branches.ts'
import { modelChain, selection, staged } from './graph.ts'
import { rateIssue } from './blockRates.ts'
import { hasModelAlternative } from './parameterInfo.ts'
import { label } from './labels.ts'
import { sliderIssues, isTextSlider } from './slider.ts'
import { acceptsField, effective, parts } from './modules.ts'

export type Hint = { message: string; field?: string; port?: string }
export function hints(w: Workflow, n: Block, spec: Spec | undefined, fields: Record<string, Field>) {
  const items: Hint[] = []
  if (!spec || spec.version !== n.version) return [{ message: '未知节点或版本，保留原始内容' }] as Hint[]
  const index = branchIndex(w)
  const attached = index.incoming.get(n.id) ?? []
  const p = effective(w, n)
  if (n.kind === 'slider') items.push(...sliderIssues(p))
  const prompts = promptList(p['sample.prompts'])
  const samplingOff = n.kind === 'sample' && p['sample.enabled'] === false
  const disabledSample =
    samplingOff ||
    (n.kind === 'sample' &&
      Array.isArray(n.params['sample.prompts']) &&
      !n.params['sample.prompts'].length &&
      !p['sample.at_start'] &&
      !p['sample.every_steps'] &&
      !p['sample.every_epochs'] &&
      !attached.some((e) => e.port === 'prompts'))
  if (n.kind === 'train') {
    const dataset = attached.find((e) => e.port === 'data')?.source
    const { adapter, stages } = modelChain(w, n.id)
    if (stages.length > 32) items.push({ port: 'adapted', message: '每条训练分支最多串联 32 个训练阶段' })
    if (
      dataset &&
      adapter &&
      adapter.params['components.adapter'] === 'lokr' &&
      index.incoming
        .get(dataset)
        ?.some((e) => e.port === 'subset' && index.byId.get(e.source)?.kind === 'slider')
    )
      items.push({ port: 'adapted', message: 'Slider LoRA 需要 LoRA，请切换微调算法' })
    const outputs = index.outgoing.get(n.id)?.filter((e) => e.out === 'output' || e.port === 'output') ?? []
    if (!outputs.length) items.push({ message: '请从右侧「保存」连接到「权重输出」', port: 'output' })
    else if (
      outputs.length > 1 ||
      outputs.some(
        (e) => e.out !== 'output' || e.port !== 'output' || index.byId.get(e.target)?.kind !== 'output',
      )
    )
      items.push({ message: '每个训练任务只能连接一个「权重输出」', port: 'output' })
    for (const port of ['sample', 'checkpoint']) {
      const links = index.outgoing.get(n.id)?.filter((e) => e.out === port || e.port === port) ?? []
      if (
        links.length > 1 ||
        links.some((e) => e.out !== port || e.port !== port || index.byId.get(e.target)?.kind !== port)
      )
        items.push({
          message: '请连接一个有效的「' + (port === 'sample' ? '采样出图' : '续训检查点') + '」',
          port,
        })
    }
  }
  for (const s of spec.inputs) {
    const incoming = attached.filter((e) => e.port === s.id)
    if (s.required && !incoming.length && !(s.id === 'prompts' && (prompts.length || disabledSample)))
      items.push({
        message: s.id === 'data' ? '请连接「数据集处理」的训练数据输出' : '请连接' + s.label,
        port: s.id,
      })
    if (!s.many && incoming.length > 1) items.push({ message: s.label + '只能有一个来源', port: s.id })
    if (incoming.some((e) => !s.types.includes(e.out)))
      items.push({ message: s.label + '类型不匹配', port: s.id })
  }
  if (attached.some((e) => !spec.inputs.some((p) => p.id === e.port)))
    items.push({ message: '未知输入端口' })
  if (grouped(w, n)) {
    const overlap = layerPlan(w, n)?.conflict
    if (overlap) items.push({ message: overlap, port: 'group' })
  }
  if (n.kind === 'value' && Object.keys(n.params).length !== 1)
    items.push({ message: '请选择一个共享参数' })
  if (n.kind === 'value' && Object.keys(n.params).some((k) => !fields[k] || !shareable(k, fields[k])))
    items.push({ message: '此参数不能共享' })
  if (['adapter', 'layers', 'new_lora', 'layer_group', 'train_stage'].includes(n.kind)) {
    const a = n.kind === 'train_stage' ? selection(w, n)[1] : String(p['components.adapter'] ?? 'lora')
    const profile = modelProfile(w, n)
    const blocks = p[a + '.blocks']
    const ranks = p['lora.block_ranks']
    if (profile && Array.isArray(ranks) && ranks.length > profile.depth)
      items.push({
        field: 'lora.block_ranks',
        message: profile.title + ' 的分层 Rank 最多可设置 ' + profile.depth + ' 层',
      })
    const layerRates = p[a + '.block_lr']
    if (profile && layerRates) {
      const message = rateIssue(layerRates, profile.depth)
      if (message) items.push({ field: a + '.block_lr', message })
    }
    const chosen = p[a + '.projections']
    if (
      profile &&
      Array.isArray(blocks) &&
      (blocks.some((b) => !Number.isInteger(b) || Number(b) < 0 || Number(b) >= profile.depth) ||
        new Set(blocks.map(Number)).size !== blocks.length)
    )
      items.push({
        field: a + '.blocks',
        message: profile.title + ' 的层号应在 0–' + (profile.depth - 1) + ' 内且不重复',
      })
    if (
      profile &&
      Array.isArray(chosen) &&
      (chosen.some((c) => !profile.targets.all.includes(String(c))) ||
        new Set(chosen.map(String)).size !== chosen.length)
    )
      items.push({ field: a + '.projections', message: '请按 ' + profile.title + ' 的投影范围重新选择' })
    if (p[a + '.targets'] === 'custom' && !p[a + '.projections']?.toString())
      items.push({ field: a + '.projections', message: '自定义目标至少选择一个投影' })
  }
  if (
    ['new_lora', 'adapter'].includes(n.kind) &&
    (!p['lora.down_init'] || p['lora.down_init'] === 'kaiming') &&
    (Number(p['lora.svd_drop_loud']) > 0 || p['lora.channel_mean'] || p['lora.channel_stats'])
  )
    items.push({ field: 'lora.down_init', message: '使用通道校准时请选择 SVD 初始化' })
  if (n.kind === 'adapter' || n.kind === 'new_lora') {
    if (p['lora.channel_mean'] && p['lora.down_init'] === 'weight_svd')
      items.push({ field: 'lora.down_init', message: '输入均值文件需要去均值 SVD' })
    if (p['lora.channel_stats'] && !(Number(p['lora.svd_drop_loud']) > 0))
      items.push({ field: 'lora.svd_drop_loud', message: '使用绝对均值文件时，排除通道数须大于 0' })
  }
  if (n.kind === 'train' && attached.some((e) => e.port === 'initial' && e.out === 'weights')) {
    const adapter = modelChain(w, n.id).adapter
    if (adapter && (effective(w, adapter)['lora.down_init'] ?? 'kaiming') !== 'kaiming')
      items.push({ port: 'initial', message: '已连接初始权重，请先移除 SVD 初始化和通道校准' })
  }
  if (Number(p['data.validation_split']) >= 1)
    items.push({ field: 'data.validation_split', message: '验证集比例必须小于 1' })
  if (n.kind === 'dataset') {
    const subsets = attached
      .filter((e) => e.port === 'subset')
      .map((e) => branchIndex(w).byId.get(e.source))
      .filter((s) => !!s)
    const held = subsets.filter((s) => effective(w, s)['data.validation_only'] === true)
    const learning = subsets.filter((s) => !held.includes(s))
    if (
      learning.length &&
      learning.every((s) => ['class', 'preserve'].includes(String(effective(w, s)['data.regularization'])))
    )
      items.push({
        port: 'subset',
        message: '正则化数据集需要搭配普通训练集，请为主数据集关闭「正则化」。',
      })
    const shares = learning.filter((s) => Number(effective(w, s)['data.sampling_share']) > 0)
    if (shares.length && (shares.length !== learning.length || learning.length < 2))
      items.push({
        port: 'subset',
        message: '按配比采样需至少两个训练数据集。请将它们都切到「配比」并填写份数。',
      })
    const slider = subsets.find((s) => s.kind === 'slider')
    if (slider && subsets.length > 1)
      items.push({ port: 'subset', message: 'Slider LoRA 只能单独接入，请断开其他数据源' })
    if (slider && isTextSlider(effective(w, slider))) {
      if (Number(p['data.validation_split']) > 0)
        items.push({
          field: 'data.validation_split',
          message: '纯文本方向没有验证图片，请将验证集比例设为 0',
        })
      if (Number(p['data.caption_dropout']) > 0)
        items.push({
          field: 'data.caption_dropout',
          message: '纯文本方向依赖固定提示词，请将文本标签丢弃概率设为 0',
        })
    }
    if (held.length && held.length === subsets.length)
      items.push({ port: 'subset', message: '至少保留一个用于训练的目录' })
    if (held.length && Number(p['data.validation_split']) > 0)
      items.push({
        field: 'data.validation_split',
        message: '验证集来源冲突，请重新确认「独立目录」或切回「按比例」',
      })
  }
  if (p['training.dynamic_batch_size'] && !p['training.max_batch_tokens'])
    items.push({ field: 'training.max_batch_tokens', message: '动态批次需要正数 Token 预算' })
  if (p['runtime.prefetch_batches'] && p['runtime.ram_cache_mib'] === 0)
    items.push({ field: 'runtime.ram_cache_mib', message: '启用预取时需要非零内存缓存' })
  function missing(field: string, message: string) {
    if (!p[field]) items.push({ field, message })
  }
  if (n.kind === 'model' && !hasModelAlternative(p)) missing('model.root', '请选择管线或本机模型分件')
  if (n.kind === 'output') missing('output.parent', '请选择输出位置')
  if (n.kind === 'subset') {
    missing('data.directory', '请选择数据目录')
    if (p['data.alpha_mask'] && p['data.mask_directory'])
      items.push({ field: 'data.mask_directory', message: '独立蒙版和透明蒙版只能选择一种' })
    if (p['data.validation_only'] && p['data.regularization'] && p['data.regularization'] !== 'off')
      items.push({ field: 'data.validation_only', message: '正则化数据集不能同时用于验证' })
    if (
      Number(p['data.sampling_share']) > 0 &&
      (p['data.validation_only'] || Number(p['data.repeats']) > 1)
    )
      items.push({
        field: 'data.sampling_share',
        message: '采样份数与重复次数、仅用于验证互斥。请切换方式。',
      })
  }
  if (n.kind === 'caption' || n.kind === 'subset') {
    if (p['data.caption_format'] === 'fixed' && !String(p['data.fixed_caption'] ?? '').trim())
      items.push({ field: 'data.fixed_caption', message: '固定提示词不能为空' })
    if (p['data.caption_format'] === 'layout_json')
      for (const k of ['prefix', 'suffix', 'flip'])
        if (p['data.' + k])
          items.push({ field: 'data.' + k, message: '布局 JSON 不支持文本标签前后缀或水平翻转' })
  }
  if (n.kind === 'state') missing('resume.state', '请选择完整保存点')
  if (n.kind === 'weights') missing('resume.weights', '请选择初始化权重')
  if (
    n.kind === 'prompts' ||
    (n.kind === 'sample' && !attached.some((e) => e.port === 'prompts') && prompts.length)
  ) {
    if (!prompts.length) {
      const consumers = index.outgoing.get(n.id)?.filter((e) => e.port === 'prompts')
      if (
        !consumers?.length ||
        !consumers.every((edge) => {
          const sampler = index.byId.get(edge.target)
          return sampler && effective(w, sampler)['sample.enabled'] === false
        })
      )
        items.push({ field: 'sample.prompts', message: '请填写至少一项采样提示词' })
    }
    for (const [i, row] of prompts.entries()) {
      const issue = promptError(row, fields)
      if (issue) {
        items.push({ field: 'sample.prompts', message: '第 ' + (i + 1) + ' 项' + issue })
        break
      }
    }
  }
  if (n.kind === 'sample' && !samplingOff) {
    const timing = p['sample.at_start'] || p['sample.every_steps'] || p['sample.every_epochs']
    if (!disabledSample && !timing && p['sample.at_end'] === false)
      items.push({ field: 'sample.at_end', message: '请指定至少一种采样时机' })
    if (p['sample.use_ema'] && users(w, n.id).some((t) => !effective(w, t)['training.ema_window']))
      items.push({ field: 'sample.use_ema', message: '部分分支未启用 EMA' })
  }
  if (warmupConflict(p))
    items.push({
      field: warmupRatio,
      message: '预热比例和预热步数只能启用一项，请在「学习率预热」选择方式',
    })
  if (p['training.warmup_start_ratio'] && !p['training.warmup_ratio'] && !p['training.warmup_steps'])
    items.push({ field: 'training.warmup_start_ratio', message: '设置起始比例时请先启用预热步数或比例' })
  if (p['training.hold_steps'] && (!p['training.schedule'] || p['training.schedule'] === 'constant'))
    items.push({ field: 'training.hold_steps', message: '峰值保持只用于衰减曲线' })
  if (p['lokr.rank'] === 0 && p['lokr.rank_dropout'])
    items.push({ field: 'lokr.rank_dropout', message: '完整第二矩阵没有可丢弃的秩通道，请改用正数 Rank' })
  if (p['lokr.factor'] === 1) items.push({ field: 'lokr.factor', message: 'LoKr 分解因子不能为 1' })
  if (p['lokr.rank'] === 0 && p['lokr.alpha'])
    items.push({ field: 'lokr.alpha', message: '完整第二矩阵需要 Alpha 为 0' })
  const shared = providers(w, n)
  if (shared.has(steps) && shared.has(epochs))
    items.push({ port: 'value', message: '训练总量只能连接一个共享参数，请保留轮次或步数中的一条连线' })
  else if (['train', 'train_stage'].includes(n.kind) && !staged(w, n) && durationConflict(p))
    items.push({ field: epochs, message: '文件同时设置了轮次和步数，请在「训练总量」选择单位' })
  if (shared.has(mpKey) && shared.has(resolutionKey))
    items.push({ port: 'value', message: '分辨率和 MP 只能连接一个共享参数' })
  if (shared.has(warmupSteps) && shared.has(warmupRatio))
    items.push({ port: 'value', message: '预热步数和比例只能连接一个共享参数，请保留一条连线' })
  const bound = new Set([
    ...providedKeys(shared),
    ...(grouped(w, n) ? groupScope : []),
    ...parts(w, n).flatMap((p) => (p.source ? p.fields : [])),
  ])
  for (const [key, value] of Object.entries(n.params)) {
    if (bound.has(key)) continue
    const f = fields[key]
    if (!f || !acceptsField(n.kind, key, f.owner, spec))
      items.push({ field: key, message: '当前组合不支持 ' + key })
    else if (
      (f.path || key === 'model.search_dirs') &&
      [value]
        .flat()
        .some((ref) => typeof ref === 'string' && /^@(model|dataset|pair|output|unbound)\//.test(ref))
    )
      items.push({ field: key, message: label(key) + ' 需要绑定本机路径' })
    else if (
      typeof value === 'number' &&
      ((f.minimum !== null && value < f.minimum) ||
        (f.maximum !== null && value > f.maximum) ||
        (f.multiple_of && value % f.multiple_of) ||
        (f.type === 'int' && !Number.isInteger(value)))
    )
      items.push({ field: key, message: key + ' 超出范围' })
    else if (key === mpKey && (typeof value !== 'number' || !validMP(value)))
      items.push({ field: key, message: 'MP 必须是数字，最多保留 6 位小数' })
    else if (f.choices.length && !f.choices.includes(value as string | number | boolean))
      items.push({ field: key, message: key + ' 选项无效' })
  }
  return items
}
