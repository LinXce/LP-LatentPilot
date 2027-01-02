import { tx } from '../i18n/core.ts'
import type { Block } from './types.ts'
import { durationKeys } from './duration.ts'
import { mixtureKeys } from './mixture.ts'
import { sizeKeys } from './size.ts'

// Whitelist the short form, after resolving links, units and conditional fields.
// Every editable value is owned by the original node, including shared inputs.
export const steps = [
  {
    id: 'model',
    get title() {
      return tx('底模')
    },
    kinds: ['model', 'dit', 'text_encoder', 'tokenizer', 'vae'],
  },
  {
    id: 'data',
    get title() {
      return tx('数据集')
    },
    kinds: ['subset', 'slider', 'caption', 'dataset', 'buckets', 'data_stage', 'data_schedule'],
  },
  {
    id: 'method',
    get title() {
      return tx('微调方式')
    },
    kinds: ['adapter', 'new_lora', 'weights', 'state'],
  },
  {
    id: 'train',
    get title() {
      return tx('训练')
    },
    kinds: ['train_stage', 'train', 'batch', 'optimizer'],
  },
  {
    id: 'runtime',
    get title() {
      return tx('显存与加速')
    },
    kinds: ['runtime', 'precision'],
  },
  {
    id: 'output',
    get title() {
      return tx('保存')
    },
    kinds: ['output', 'checkpoint'],
  },
] as const
export type SimpleStep = (typeof steps)[number]['id']

const fields: Record<SimpleStep, string[]> = {
  model: [
    'components.base_model',
    'model.root',
    'model.offline',
    'model.transformer',
    'model.text_encoder',
    'model.tokenizer',
    'model.vae',
  ],
  data: [
    'data.directory',
    'data.end_step',
    'data.end_epoch',
    'data.caption_format',
    'data.fixed_caption',
    ...mixtureKeys,
    ...sizeKeys,
    'data.validation_only',
    'data.regularization',
    'data.buckets',
    'data.bucket_step',
    'data.slider_mode',
    'data.slider_negative_dir',
    'data.slider_positive_dir',
    'data.slider_target',
    'data.slider_positive',
    'data.slider_negative',
  ],
  method: [
    'components.adapter',
    'lora.rank',
    'lora.alpha',
    'lora.dora',
    'lora.up_lr_ratio',
    'lora.dora_lr_ratio',
    'lokr.rank',
    'lokr.alpha',
    'loha.rank',
    'loha.alpha',
    'boft.block_size',
    'boft.stages',
    'boft.constraint',
    'resume.weights',
    'resume.state',
  ],
  train: [
    ...durationKeys,
    'training.batch_size',
    'training.gradient_accumulation_steps',
    'training.optimizer',
    'training.learning_rate',
  ],
  runtime: [
    'training.gradient_checkpointing',
    'runtime.adaptive_cache',
    'runtime.adaptive_cache_policy',
    'runtime.low_vram',
  ],
  output: [
    'output.parent',
    'output.directory',
    'output.name',
    'training.save_every',
    'training.save_every_epochs',
    'training.checkpoint_every',
    'training.checkpoint_every_epochs',
  ],
}

const groups = new Map<string, SimpleStep>()
for (const step of steps) for (const kind of step.kinds) groups.set(kind, step.id)
const owners = new Map<string, SimpleStep>()
for (const step of steps) for (const key of fields[step.id]) owners.set(key, step.id)
const parts = ['model.transformer', 'model.vae', 'model.tokenizer', 'model.text_encoder']

export function groupFor(node: Pick<Block, 'kind' | 'params'>) {
  if (node.kind === 'value') return owners.get(Object.keys(node.params)[0])
  return groups.get(node.kind)
}

export function basicField(
  group: SimpleStep,
  node: Pick<Block, 'kind' | 'params'>,
  row: { key: string; required: boolean; allowed: boolean; modified: boolean; value: unknown },
) {
  const { key } = row
  if (!row.allowed) return false
  if (group === 'model' && parts.includes(key)) return node.kind !== 'model' || !!row.value
  if (key === 'output.directory') return !!row.value
  if (key === 'output.parent' && node.params['output.directory']) return false
  if (key === 'runtime.low_vram') return row.value === true
  if (key === 'data.fixed_caption') return row.required || !!row.value
  if (key === 'data.validation_only') return row.value === true
  if (key === 'data.regularization') return !!row.value && row.value !== 'off'
  if (key === 'training.extra_steps') return row.modified
  if (row.required && (row.value == null || row.value === '')) return true
  return owners.get(key) === group
}
