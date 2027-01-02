import { tx } from '../i18n/core.ts'
import { display, label } from './labels.ts'
import { sliderMode, sliderKeys, sliderTarget, isTextSlider } from './slider.ts'
import { epochs, isDuration, steps } from './duration.ts'
import { isWarmup, warmupRatio } from './warmup.ts'
import { intervalFor, intervalSuffix } from './intervals.ts'
import { startField } from './startMode.ts'
import type { Field, Params, Value } from './types.ts'

export const modelAlternatives = [
  'model.search_dirs',
  'model.transformer',
  'model.text_encoder',
  'model.tokenizer',
  'model.vae',
]
export const hasModelAlternative = (values: Params) =>
  modelAlternatives.some((key) => !!values[key]?.toString().trim())

export function parameterHeading(key: string) {
  if (isDuration(key)) return tx('训练总量')
  if (isWarmup(key)) return tx('学习率预热')
  if (key === 'data.validation_only') return tx('数据集用途')
  if (key === 'data.validation_split') return tx('验证集来源')
  return label(key)
}

// The handbook and the node finder expose both the grouped control and the
// original per-field label, so either name locates the corresponding parameter.
export function parameterCaption(key: string) {
  const group = startField(key) ? tx('训练起点') : (intervalFor(key)?.title ?? parameterHeading(key))
  const name = label(key)
  return name === group ? name : group + ' · ' + name
}
export function editorDefault(key: string, field: Field) {
  if (key === 'components.base_model') return 'moss_image_base'
  if (key === 'components.adapter') return 'lora'
  if (key === epochs) return 1
  return field.default
}

// Catalog.required describes native TOML. The editor binds resources and also
// requires fields for specific modes that are optional elsewhere in the graph.
export function requiredParameter(kind: string, key: string, field: Field, values: Params) {
  if (field.required || kind === 'value') return true
  if (kind === 'slider')
    return (
      key === sliderMode ||
      (sliderKeys(values).includes(key) && (key !== sliderTarget || isTextSlider(values)))
    )
  if (key === 'model.root') return !hasModelAlternative(values)
  if (['data.directory', 'output.parent', 'resume.state', 'resume.weights'].includes(key)) return true
  if (key === 'sample.prompts' && kind === 'sample' && values['sample.enabled'] === false) return false
  if (key === 'sample.prompts')
    return (
      kind === 'prompts' ||
      (kind === 'sample' && !(key in values)) ||
      !!(
        values[key]?.toString() ||
        values['sample.at_start'] ||
        values['sample.every_steps'] ||
        values['sample.every_epochs']
      )
    )
  if (key === 'data.fixed_caption') return values['data.caption_format'] === 'fixed'
  if (key.endsWith('.projections')) return values[key.split('.')[0] + '.targets'] === 'custom'
  if (key === 'training.max_batch_tokens') return !!values['training.dynamic_batch_size']
  if (key === 'runtime.ram_cache_mib') return Number(values['runtime.prefetch_batches']) > 0
  return false
}
export function requirementNote(key: string) {
  if (key === sliderTarget) return tx('文本方向必填。配对图片可共用此描述，留空时读取同名 .txt。')
  if (intervalFor(key)?.kind === 'checkpoint')
    return tx('新建续训检查点节点默认每轮保存一次。填 -1 时跟随权重的同一项间隔。')
  if (key === 'model.root' || modelAlternatives.includes(key))
    return tx('管线目录、搜索目录或本机分件至少提供一处。')
  if (key === 'data.fixed_caption') return tx('选择固定提示词格式时必填。')
  if (key.endsWith('.projections')) return tx('使用自定义投影时至少选择一项。')
  if (key === 'training.max_batch_tokens') return tx('开启动态批次时必须大于 0。')
  if (key === 'runtime.ram_cache_mib') return tx('启用预取时必须大于 0。')
  if (key === 'sample.prompts') return tx('采样时至少填写一条提示词。')
  if (key === 'data.recursive') return tx('首次绑定数据目录时画布会默认开启，已设置的值保留。')
  return ''
}

export function parameterValue(key: string, field: Field, value: Value, empty: string) {
  if (value === '') return empty
  if (key === 'data.validation_only') return value ? tx('仅用于验证') : tx('参与训练')
  if (Array.isArray(value)) {
    if (key === 'data.resolutions') return value.join(' / ') + ' px'
    if (!value.length) return key.endsWith('.blocks') ? tx('全部层') : empty
    return display(value)
  }
  if (!field.choices.length && typeof value === 'string') return value
  const text = display(value)
  if (key === steps || key === epochs) return text + (key === steps ? tx(' 步') : tx(' 轮'))
  if (key === warmupRatio && Number(value) > 0)
    return text + '（' + Number((Number(value) * 100).toFixed(6)) + '%）'
  if (key === 'data.megapixels') return text + ' MP'
  if (key === 'data.resolution') return text + ' px'
  if (key === 'data.bucket_step')
    return value === 0 ? tx('自动（{0} px）', field.multiple_of) : text + ' px'
  if ((isWarmup(key) || key === 'data.validation_split') && value === 0) return tx('0（关闭）')
  if (intervalFor(key)) {
    if (value === -1) return tx('-1（跟随权重）')
    if (value === 0) return tx('0（关闭）')
    return text + ' ' + intervalSuffix(key, value)
  }
  return text
}
export function fieldExplanation(key: string, field: Field) {
  if (key === 'lora.up_lr_ratio')
    return tx(
      'LoRA+ 单独调整上投影学习率。首次开启为下投影的 2 倍，设为 1 即关闭。再次开启会恢复上次的倍率。',
    )
  if (key === 'lora.targets')
    return tx(
      '选择这组层训练的投影。不同层想分别练 FFN 和注意力时，可将两个「分层训练策略」连到同一个「新建 LoRA」。每个投影只能由一组负责。',
    )
  if (key === 'lora.block_ranks')
    return tx(
      '按可训练参数总数分配各层 Rank。分组手填的 Rank 优先，未指定的层继承全局 Rank。Alpha 保持原值，缩放为 Alpha / Rank。分配在开训前确定，续训须沿用原表。',
    )
  if (key === 'data.validation_split')
    return tx('按比例从训练数据中划分验证图片，0 关闭，也可以指定只用于验证的目录。')
  if (key === 'data.directory')
    return tx('从数据集管理中选用，或指定图片与同名标签所在的本地目录。固定提示词无需标签文件。')
  if (key === 'data.caption_format')
    return tx(
      '新建时默认自动识别，逐张解析文本、标签、MOSS 布局或多长度 JSON。旧配置省略此项时仍按文本读取。',
    )
  if (key === 'output.export_ema')
    return tx('启用 EMA 平滑后可额外导出一份 -ema 权重。旧工作流省略此项时跟随平滑设置。')
  if (isDuration(key))
    return key === epochs
      ? tx('完整遍历训练数据一次计 1 轮。预检时计算总步数。')
      : tx('每次优化器更新计 1 步，包含续训已完成的步数。')
  if (isWarmup(key))
    return key === warmupRatio
      ? tx('按总更新步数的比例预热，0.05 表示 5%。填 0 关闭。')
      : tx('按优化器更新次数预热。填 0 关闭。')
  return tx(field.detail)
}
export function defaultText(key: string, field: Field, resetValue: Value, placeholder?: string) {
  if (placeholder) return placeholder
  if (key === epochs) return tx('1 轮（首次切换）')
  return parameterValue(key, field, resetValue, tx('无'))
}
