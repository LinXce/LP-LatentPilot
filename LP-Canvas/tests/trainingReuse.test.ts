import assert from 'node:assert/strict'
import test from 'node:test'
import { example, link, node, newBlock, offline } from '../src/flow/graph.ts'
import { defaultWorkflow, preset } from '../src/flow/trainingTemplates.ts'
import { prepareReuse, previewReuse } from '../src/flow/trainingReuse.ts'
import { withMessages } from '../src/i18n/core.ts'
import { english } from '../src/i18n/english.ts'
import { effective, expandParts } from '../src/flow/modules.ts'
import { recordEdit, stepHistory } from '../src/flow/pageHistory.ts'
import { exchange } from '../src/flow/documents.ts'
import type { Snapshot } from '../src/run/protocol.ts'
import type { Workflow } from '../src/flow/types.ts'

function record() {
  const flow = defaultWorkflow()
  node(flow, 'output')!.params['output.parent'] = '@out/old'
  node(flow, 'subset')!.params['data.directory'] = '@data/old'
  const runtime = newBlock(
    'runtime',
    0,
    0,
    {
      'runtime.device': 'cuda',
      'runtime.compute_mode': 'fast_int8',
      'runtime.base_storage': 'int8',
      'runtime.cache_dir': '@private',
      'runtime.vram_budget_gib': 16,
      'runtime.auto_offload': true,
      'training.precision': 'bf16',
    },
    'accel',
  )
  runtime.acceleration = 'speed'
  flow.nodes.push(runtime)
  flow.edges.push(link(runtime.id, 'train', 'runtime'))
  return {
    flow,
    target: 'train',
    config: {
      lora: {
        rank: 32,
        alpha: 128,
        blocks: Array.from({ length: 32 }, (_, i) => 10 + i),
        targets: 'all',
        projections: [],
        block_ranks: [],
      },
      training: {
        optimizer: 'muon',
        momentum: 0.97,
        learning_rate: 0.0003,
        schedule: 'constant',
        warmup_steps: 0,
        warmup_ratio: 0.05,
        min_lr_ratio: 0,
        max_steps: 100,
        max_epochs: 50,
        batch_size: 2,
        gradient_accumulation_steps: 4,
      },
      runtime: { device: 'cuda', adaptive_cache: true, attention_backend: 'flash' },
      output: { name: 'old', parent: 'C:/not-allowed' },
      data: { directory: 'C:/not-allowed' },
    },
    engine: '0.5.0',
    signature: 'test',
  } as unknown as Snapshot
}
const apply = (w: Workflow, keys: string[], r = record()) =>
  previewReuse(prepareReuse(w, r, offline), new Set(keys)).next
const option = (w: Workflow, key: string, r = record()) =>
  prepareReuse(w, r, offline).options.find((o) => o.id === key)!
function split(w: Workflow, kind: string, part: string) {
  return {
    ...w,
    ...expandParts(
      w,
      w.nodes.find((n) => n.kind === kind)!,
      offline.capabilities.nodes,
      part,
    ),
  }
}

test('only selected fields change even when ids differ, one undo restores the entire graph', () => {
  const source = record(),
    w = defaultWorkflow()
  node(w, 'train')!.params['training.max_steps'] = 20
  node(w, 'output')!.params['output.parent'] = '@new'
  const input = JSON.stringify({ source, w })
  const plan = prepareReuse(w, source, offline)
  const { next, added, changes } = previewReuse(plan, new Set(['layers', 'rank', 'optimizer', 'lr']))
  assert.deepEqual(
    added.map((n) => n.kind),
    ['optimizer'],
  )
  assert.equal(changes.find((c) => c.key === 'lora.blocks')?.after, '10-41 层')
  const opt = next.nodes.find((n) => n.kind === 'optimizer')!
  assert.equal(opt.params['training.learning_rate'], 0.0003)
  assert.equal(opt.params['training.momentum'], 0.97)
  assert.equal(opt.params['training.warmup_ratio'], 0.05)
  assert.equal(node(next, 'adapter')!.params['lora.rank'], 32)
  assert.equal(node(next, 'adapter')!.params['lora.alpha'], 128)
  for (const kind of ['train', 'output', 'model', 'subset', 'prompts', 'dataset', 'sample'])
    assert.equal(node(next, kind), node(w, kind))
  assert.equal(JSON.stringify({ source, w }), input)
  const page = { undo: [] as Workflow[], redo: [] as Workflow[] }
  const edited = recordEdit(page, w, { nodes: next.nodes, edges: next.edges })!
  assert.equal(page.undo.length, 1)
  assert.deepEqual(stepHistory(page, edited, true)?.nodes, w.nodes)
  assert.deepEqual(stepHistory(page, w, false)?.edges, next.edges)
})

test('split routing, exclusive warmup and duration remain valid in the submitted graph', () => {
  let w = preset()
  const opt = node(w, 'optimizer')!
  opt.params['training.optimizer'] = 'adamw'
  opt.params['training.adamw_update'] = 'auto'
  opt.params['training.beta1'] = 0.85
  const original = structuredClone(opt.params)
  w = split(split(split(w, 'optimizer', 'schedule'), 'schedule', 'warmup'), 'optimizer', 'muon_kernel')
  const next = apply(w, ['optimizer', 'lr', 'duration'])
  const all = effective(next, node(next, 'optimizer')!)
  assert.equal(all['training.warmup_ratio'], 0.05)
  assert.equal(all['training.warmup_steps'], undefined)
  assert.equal(all['training.optimizer'], 'muon')
  assert.equal(all['training.adamw_update'], undefined)
  assert.equal(all['training.beta1'], undefined)
  assert.equal(all['training.min_lr_ratio'], undefined)
  const request = exchange(next, 'test')
  const keys = request.nodes.flatMap((n) => Object.keys(n.params))
  assert.equal(keys.filter((k) => k === 'training.warmup_ratio').length, 1)
  assert.equal(keys.includes('training.max_steps'), false)
  assert.equal(node(next, 'train')!.params['training.max_epochs'], 50)
  assert.equal(
    node(next, 'train')!.inactive?.['training.max_steps'],
    node(w, 'train')!.params['training.max_steps'],
  )
  assert.deepEqual(opt.params, original)
})
test('a shared branch, shared value, resume or incompatible ranks refuse the whole selection', () => {
  const shared = example()
  shared.nodes.push(newBlock('train', 0, 400, {}, 'other'))
  shared.edges.push(link('adapter', 'other', 'adapted'))
  assert.throws(() => apply(shared, ['batch', 'rank']), /多个训练目标/)
  assert.equal(node(shared, 'train')!.params['training.batch_size'], undefined)
  const linked = example()
  linked.nodes.push(newBlock('value', 0, 0, { 'lora.rank': 8 }, 'pin'))
  linked.edges.push(link('pin', 'adapter', 'value'))
  assert.match(option(linked, 'rank').reason!, /共享参数/)
  const resume = example()
  resume.nodes.push(newBlock('state', 0, 0, {}, 'resume'))
  resume.edges.push(link('resume', 'train', 'initial', 'state'))
  assert.match(option(resume, 'optimizer').reason!, /续训/)
  const lokr = example()
  node(lokr, 'adapter')!.params['components.adapter'] = 'lokr'
  assert.match(option(lokr, 'rank').reason!, /算法/)
  const r = record()
  r.config.lora.rank = -2
  assert.throws(() => apply(example(), ['rank'], r), /范围|无效/)
  assert.throws(() => apply(example(), []), /先选择/)
})
test('reuse localizes built-in names without translating a user label or changing applied values', () => {
  const w = defaultWorkflow()
  const data = record()
  const rank = (flow: Workflow) => node(apply(flow, ['rank'], data), 'adapter')!.params
  const expected = rank(w)
  const shared = example()
  shared.nodes.push(newBlock('train', 0, 400, {}, 'other'))
  shared.edges.push(link('adapter', 'other', 'adapted'))
  withMessages('en', english, () => {
    assert.deepEqual(rank(w), expected)
    assert.match(option(shared, 'rank', data).reason!, /share Adapter/)
    node(shared, 'adapter')!.label = '训练任务'
    assert.match(option(shared, 'rank', data).reason!, /share 训练任务/)
  })
})

test('full-matrix LoKr parks incompatible overrides without sending them to the engine', () => {
  const w = example(),
    r = record()
  node(w, 'adapter')!.params = {
    'components.adapter': 'lokr',
    'lokr.rank': 16,
    'lokr.alpha': 32,
    'lokr.rank_dropout': 0.1,
  }
  node(r.flow, 'adapter')!.params = { 'components.adapter': 'lokr', 'lokr.rank': 0 }
  r.config.lokr = { rank: 0, alpha: 0, factor: 0 }
  const { next, changes } = previewReuse(prepareReuse(w, r, offline), new Set(['rank']))
  const adapter = node(next, 'adapter')!
  assert.equal(adapter.params['lokr.rank'], 0)
  assert.equal(adapter.inactive?.['lokr.alpha'], 32)
  assert.equal(adapter.inactive?.['lokr.rank_dropout'], 0.1)
  for (const key of ['lokr.alpha', 'lokr.rank_dropout']) {
    assert.equal(changes.find((c) => c.key === key)?.after, '未启用')
    assert.equal(
      exchange(next, 'test').nodes.some((n) => key in n.params),
      false,
    )
  }
})
test('manual acceleration uses the actual graph, never a measured hardware choice or device path', () => {
  const w = preset()
  const runtime = node(w, 'runtime')!
  runtime.params['runtime.vram_budget_gib'] = 8
  runtime.params['runtime.cache_dir'] = '@my-cache'
  const next = apply(w, ['runtime'])
  const n = node(next, 'runtime')!
  assert.equal(n.acceleration, 'speed')
  assert.equal(n.params['runtime.vram_budget_gib'], 8)
  assert.equal(n.params['runtime.cache_dir'], '@my-cache')
  assert.equal(n.params['runtime.compute_mode'], 'fast_int8')
  assert.equal(n.params['runtime.attention_backend'], undefined)
  assert.equal(n.params['runtime.adaptive_cache'], undefined)
})
test('paths are explicit opt-ins, mask and per-image data stay safe, prompt reuse does not turn on sampling', () => {
  const w = example()
  const next = apply(w, ['dataset', 'output', 'prompts'])
  assert.equal(node(next, 'output')!.params['output.parent'], '@out/old')
  assert.equal(node(next, 'output')!.params['output.name'], 'moss-study')
  assert.equal(node(next, 'subset')!.params['data.directory'], '@data/old')
  const sampler = next.nodes.find((n) => n.kind === 'sample')!
  assert.equal(sampler.params['sample.enabled'], false)
  assert.ok(sampler.params['sample.negative_prompt'])
  assert.ok(Array.isArray(sampler.params['sample.prompts']))
  node(w, 'subset')!.params['data.mask_directory'] = '@masks'
  assert.match(option(w, 'dataset').reason!, /蒙版/)
  const raw = record()
  node(raw.flow, 'output')!.params['output.parent'] = 'C:/forbidden'
  assert.match(option(w, 'output', raw).reason!, /路径/)
})
test('reusing old prompts makes inherited sizes explicit without enabling sampling', () => {
  const w = defaultWorkflow(),
    r = record()
  node(r.flow, 'prompts')!.params = { 'sample.prompts': ['forest'], 'sample.negative_prompt': 'snow' }
  Object.assign(node(r.flow, 'sample')!.params, { 'sample.width': 768, 'sample.height': 512 })
  const out = apply(w, ['prompts'], r)
  assert.deepEqual(node(out, 'prompts')!.params['sample.prompts'], [
    { prompt: 'forest', width: 768, height: 512 },
  ])
  assert.equal(node(out, 'sample')!.params['sample.enabled'], false)
})
test('do not apply the recorded fast INT8 mode to a CPU destination', () => {
  const w = preset()
  node(w, 'runtime')!.params['runtime.device'] = 'cpu'
  assert.throws(() => apply(w, ['rank', 'runtime']), /CUDA/)
  assert.equal(node(w, 'runtime')!.params['runtime.device'], 'cpu')
})
test('one step or epoch mode never writes both, unrelated Prodigy values do not become a learning rate', () => {
  const w = example(),
    r = record()
  node(w, 'train')!.params['training.max_epochs'] = 2
  r.config.training.max_epochs = 0
  r.config.training.max_steps = 100
  r.config.training.optimizer = 'prodigy'
  r.config.training.learning_rate = 1
  const out = apply(w, ['duration', 'optimizer'], r)
  assert.equal(node(out, 'train')!.params['training.max_steps'], 100)
  assert.equal(node(out, 'train')!.params['training.max_epochs'], undefined)
  assert.equal(out.nodes.find((n) => n.kind === 'optimizer')!.params['training.learning_rate'], 1)
  assert.equal(
    prepareReuse(w, r, offline).options.find((c) => c.id === 'lr'),
    undefined,
  )
})
