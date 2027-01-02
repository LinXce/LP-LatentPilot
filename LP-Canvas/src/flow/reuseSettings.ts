import { tx } from '../i18n/core.ts'
import { enabled } from './conditional.ts'
import { durationKey, durationKeys } from './duration.ts'
import { warmupKey, warmupKeys } from './warmup.ts'
import { policyOf } from './acceleration.ts'
import { effective } from './modules.ts'
import { promptList } from './promptRows.ts'
import { branchIndex } from './branches.ts'
import { modelChain, selection, upstream } from './graph.ts'
import type { Block, Params, Snapshot, Value, Workflow } from './types.ts'
import type { Snapshot as RunSnapshot } from '../run/protocol.ts'

export const strategyKey = 'acceleration'
export type ReuseSetting = {
  id: string
  title: string
  host: string
  values: Record<string, Value | undefined>
  reason?: string
  note?: string
}
const training = (names: string) => names.split(' ').map((name) => 'training.' + name)
const optimizer = training(
  'optimizer beta1 beta2 eps adafactor_clip_threshold prodigy_d_coef prodigy_bias_correction prodigy_safeguard_warmup momentum nesterov muon_momentum_precision muon_orthogonalization_precision ns_steps adjust_lr_fn muon_update adamw_update muon_batch weight_decay max_grad_norm',
)
const schedule = training(
  'learning_rate schedule warmup_steps warmup_ratio warmup_start_ratio hold_steps lr_cycles lr_power min_lr_ratio',
)
const batch = training(
  'batch_size gradient_accumulation_steps max_batch_tokens dynamic_batch_size token_bucketing drop_last',
)
// Only transfer explicit compute choices. Device, memory budget, caches, paths,
// diagnostic profiling and the planner's machine-specific decisions stay local.
const runtime = [
  ...training('precision adapter_precision gradient_checkpointing'),
  ...'compute_mode kernel_mode lora_forward lora_down lora_int8_projections lora_backward lokr_mix lokr_projection norm_rope int8_decode convrot fp8_decode fp8_gemm grouped_gemm nvfp4_forward int8_gemm ffn_chunk_rows ffn_gate_cache moss_frozen_ffn moss_gate_gradient moss_residual_fusion moss_cache_policy moss_tile_order moss_lokr_backward moss_single_attention moss_flash_varlen async_activation_offload moss_fp32_residual moss_residual_rotation attention_backend weight_prefetch low_vram offload_blocks base_storage activation_cache_mib auto_checkpoint adaptive_cache adaptive_cache_policy activation_offload auto_offload reuse_base vae_tiling moss_int8_split moss_input_fusion nvfp4_backward'
    .split(' ')
    .map((k) => 'runtime.' + k),
]

export function branchHosts(w: Workflow) {
  const active = upstream(w)
  const task = branchIndex(w).byId.get(w.target)
  if (task?.kind !== 'train') throw Error(tx('请先在工作流中选择一个训练目标'))
  const byKind = (kind: string) => w.nodes.filter((n) => active.has(n.id) && n.kind === kind)
  const host = (kind: string): Block | undefined => {
    if (kind === 'adapter') return modelChain(w, w.target).adapter
    const nodes = byKind(kind)
    if (nodes.length === 1) return nodes[0]
  }
  return { task, byKind, host }
}

export function reuseSettings(source: Workflow, record: RunSnapshot, dest: Workflow, schema: Snapshot) {
  const from = branchHosts(source),
    to = branchHosts(dest)
  const specs = schema.capabilities.nodes
  const [base, method] = selection(source, from.task)
  const [newBase, newMethod] = selection(dest, to.task)
  const fields = schema.catalogs[newBase + '/' + newMethod]?.fields
  if (!fields) throw Error(tx('当前训练目标的底模或算法暂不受支持'))
  const family = (id: string) =>
    schema.capabilities.components.base_models?.find((m) => m.id === id)?.architecture ?? id
  const algorithm = method !== newMethod ? tx('微调算法不同') : undefined
  const architecture = family(base) !== family(newBase) ? tx('底模架构不同') : undefined
  const groups = from.byKind('layer_group').length || to.byKind('layer_group').length
  const staged = from.byKind('train_stage').length || to.byKind('train_stage').length
  const resumed = to.byKind('state').length
  const weights = to.byKind('weights').length
  const options: ReuseSetting[] = []
  function explicit(kind: string) {
    const n = from.host(kind)
    return n ? effective(source, n, specs) : {}
  }
  function recorded(keys: readonly string[], kind: string) {
    const raw = explicit(kind)
    const values: Params = {}
    for (const key of keys) {
      const [section, name] = key.split('.')
      const v = record.config[section]?.[name] ?? raw[key]
      if (v != null) values[key] = v
    }
    return values
  }
  function add(
    id: string,
    title: string,
    host: string,
    values: ReuseSetting['values'],
    reason?: string,
    note?: string,
  ) {
    if (resumed && id !== 'prompts' && id !== 'output') reason = tx('完整续训需要保留原训练配置')
    options.push({ id, title, host, values, reason, note })
  }
  const common =
    algorithm ||
    (weights ? tx('已绑定初始化权重，需保持结构一致') : groups ? tx('分层训练策略需要逐组核对') : undefined)
  const layers = recorded(
    ['blocks', 'targets', 'projections'].map((k) => method + '.' + k),
    'adapter',
  )
  add(
    'layers',
    tx('训练层与投影'),
    'adapter',
    {
      ...layers,
      ...(layers[method + '.targets'] && layers[method + '.targets'] !== 'custom'
        ? { [method + '.projections']: undefined }
        : {}),
    },
    common || architecture || (staged ? tx('分阶段训练单独指定了训练层') : undefined),
  )
  const ranks = recorded(
    method === 'boft'
      ? ['boft.block_size', 'boft.stages', 'boft.constraint']
      : [
          method + '.rank',
          method + '.alpha',
          ...(method === 'lora' ? ['lora.block_ranks'] : method === 'lokr' ? ['lokr.factor'] : []),
        ],
    'adapter',
  )
  // Full-matrix LoKr cannot use either decomposition-only override.
  // Keep them in the destination draft just like switching modes by hand.
  const fullMatrix = method === 'lokr' && ranks['lokr.rank'] === 0
  add(
    'rank',
    method === 'boft' ? tx('蝶形分块与约束') : tx('Rank 与 Alpha'),
    'adapter',
    fullMatrix ? { ...ranks, 'lokr.alpha': undefined, 'lokr.rank_dropout': undefined } : ranks,
    common ||
      (Array.isArray(ranks['lora.block_ranks']) && ranks['lora.block_ranks'].length
        ? architecture
        : undefined),
  )

  const optim = recorded(optimizer, 'optimizer')
  const lr = recorded(schedule, 'optimizer')
  const currentOptimizer = to.host('optimizer')
  const current = currentOptimizer && effective(dest, currentOptimizer, specs)['training.optimizer']
  const switchRate =
    !!optim['training.optimizer'] &&
    ((current ?? fields['training.optimizer']?.default) === 'prodigy') !==
      (optim['training.optimizer'] === 'prodigy')
  const controlled = (values: Params, keys: string[]) => {
    const out: ReuseSetting['values'] = { ...values }
    for (const key of keys) if (!enabled(key, values, 'optimizer', fields)) out[key] = undefined
    return out
  }
  const optionsForOptimizer = optim['training.optimizer'] ? controlled(optim, optimizer) : {}
  const learning = lr['training.schedule'] ? controlled(lr, schedule) : { ...lr }
  if (warmupKeys.some((k) => k in lr)) {
    const warmup = warmupKey(lr)
    for (const key of warmupKeys) if (key !== warmup) learning[key] = undefined
  }
  const stageReason = staged ? tx('每个训练阶段有独立的学习率与时长') : undefined
  if (switchRate)
    add(
      'optimizer',
      tx('优化器与学习率'),
      'optimizer',
      { ...optionsForOptimizer, ...learning },
      stageReason ||
        (learning['training.learning_rate'] == null ? tx('旧快照缺少对应的学习率') : undefined),
      tx('Prodigy 使用学习率倍率，切换时需同步复用学习率。'),
    )
  else {
    add(
      'optimizer',
      tx('优化器'),
      'optimizer',
      optionsForOptimizer,
      optim['training.optimizer'] ? undefined : tx('此快照没有记录优化器'),
    )
    add('lr', tx('学习率与预热'), 'optimizer', learning, stageReason)
  }
  const strategy = from.host('runtime')
  if (strategy) {
    const raw = explicit('runtime')
    const choices: ReuseSetting['values'] = { [strategyKey]: policyOf(strategy) }
    for (const key of runtime) if (fields[key]) choices[key] = raw[key]
    add(
      'runtime',
      tx('训练加速与算子'),
      'runtime',
      choices,
      algorithm || architecture,
      tx('保留当前设备、预算和缓存路径。自动项将在本机重新预检。'),
    )
  }
  add('batch', tx('批次与梯度累积'), 'train', recorded(batch, 'train'))
  const duration = recorded(durationKeys, 'train')
  const unit = durationKey(duration)
  if (unit in duration)
    add(
      'duration',
      tx('训练步数或轮次'),
      'train',
      Object.fromEntries(durationKeys.map((k) => [k, k === unit ? duration[k] : undefined])),
      from.byKind('data_schedule').length || to.byKind('data_schedule').length
        ? tx('数据集排布已指定时长')
        : stageReason,
    )
  const prompts = explicit('sample')
  if (from.host('sample')) {
    const values = {
      ...recorded(
        ['sample.prompts', 'sample.negative_prompt', 'sample.seed', 'sample.width', 'sample.height'],
        'sample',
      ),
      ...prompts,
    }
    // Legacy text lists inherit dimensions from the old sampler, which
    // need not match the sampler receiving the prompts.
    const width = values['sample.width'],
      height = values['sample.height']
    const list = promptList(values['sample.prompts']).map((row) =>
      typeof row === 'string' && typeof width === 'number' && typeof height === 'number'
        ? { prompt: row, width, height }
        : row,
    )
    if (list.length)
      add(
        'prompts',
        tx('采样提示词'),
        'sample',
        {
          'sample.prompts': list,
          'sample.negative_prompt': values['sample.negative_prompt'] ?? '',
          ...(values['sample.seed'] != null ? { 'sample.seed': values['sample.seed'] } : {}),
        },
        undefined,
        tx('包含提示词、每张图的尺寸和种子。保持当前采样开关与频率。'),
      )
  }
  // Use only portable paths in the submitted workflow, never absolute paths
  // resolved by the worker or its allocated output directory.
  const data = explicit('subset')['data.directory']
  const targetData = to.host('subset')
  if (data) {
    const p = targetData && effective(dest, targetData, specs)
    const unsafe =
      p && (p['data.mask_directory'] || (Array.isArray(p['data.edits']) && p['data.edits'].length))
    add(
      'dataset',
      tx('数据集目录'),
      'subset',
      { 'data.directory': data },
      !p ? tx('仅支持单个普通数据集') : unsafe ? tx('当前数据集绑定了蒙版或逐图编辑') : undefined,
      tx('只换目录，保留标签和处理选项。'),
    )
  }
  const output = explicit('output')['output.parent']
  if (output)
    add(
      'output',
      tx('输出位置'),
      'output',
      { 'output.parent': output },
      undefined,
      tx('保留当前输出名称和保存频率。'),
    )
  return options
}
