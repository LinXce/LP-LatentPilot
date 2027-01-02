import type { Component } from 'vue'
import { directKernel, directOperators, kernelKinds } from './acceleration.ts'
import { cardScale, defaultCardWidth, height, width } from './dimensions.ts'
export { height, width } from './dimensions.ts'
import { theme } from '../theme.ts'
import {
  CircuitBoard,
  ListOrdered,
  Thermometer,
  SlidersVertical,
  Gauge,
  Binary,
  BookOpenText,
  Frame,
  Tags,
  FlipHorizontal2,
  Ratio,
  HardDrive,
  Microchip,
  Zap,
  ArrowLeftRight,
  Grid2x2,
  Rows3,
  Focus,
  Orbit,
  RefreshCw,
  MemoryStick,
  Spline,
  Waves,
  Scale,
  Activity,
  TextQuote,
  ScanEye,
  Box,
  Boxes,
  ChartSpline,
  ChartNoAxesCombined,
  ChartLine,
  TestTubeDiagonal,
  Database,
  Images,
  Layers3,
  Settings2,
  SlidersHorizontal,
  Cpu,
  Scan,
  History,
  FileInput,
  GitBranch,
  Workflow,
  PackageOpen,
} from '@lucide/vue'
import type { Block, Point, Spec, Pin, Workflow as Graph, View } from './types'
export const groups = [
  {
    name: '模型与数据',
    kinds: ['model', 'new_lora', 'adapter', 'subset', 'slider', 'dataset', 'data_stage', 'data_schedule'],
  },
  { name: '参数与范围', kinds: ['layers', 'layer_group', 'lora_init', 'calibration', 'batch', 'value'] },
  {
    name: '训练配置',
    kinds: ['train', 'train_stage', 'optimizer', 'runtime', 'output', 'checkpoint', 'sample', 'prompts'],
  },
  { name: '模型分件', kinds: ['dit', 'text_encoder', 'tokenizer', 'vae'] },
  { name: '数据处理', kinds: ['caption', 'augment', 'buckets', 'validation', 'preview', 'statistics'] },
  {
    name: '训练策略',
    kinds: [
      'precision',
      'dtypes',
      'cache',
      'schedule',
      'warmup',
      'update_limits',
      'noise',
      'loss',
      'ema',
      'grad_monitor',
    ],
  },
  {
    name: '训练算子',
    kinds: [...directOperators, 'muon_kernel', 'kernels'],
  },
  { name: '恢复训练', kinds: ['state', 'weights'] },
  { name: '运行结果', kinds: ['plan_preview', 'chart', 'comparison', 'gallery', 'artifacts'] },
]
export const icons: Record<string, Component> = {
  dit: CircuitBoard,
  text_encoder: Binary,
  tokenizer: BookOpenText,
  vae: Frame,
  caption: Tags,
  augment: FlipHorizontal2,
  buckets: Ratio,
  preview: ScanEye,
  statistics: ChartSpline,
  plan_preview: Workflow,
  cache: HardDrive,
  precision: Microchip,
  dtypes: Gauge,
  warmup: Thermometer,
  update_limits: SlidersVertical,
  kernels: Zap,
  lora_kernel: ArrowLeftRight,
  int8_kernel: Grid2x2,
  ffn_kernel: Rows3,
  attention_kernel: Focus,
  norm_kernel: Orbit,
  muon_kernel: RefreshCw,
  transfer: MemoryStick,
  schedule: Spline,
  noise: Waves,
  loss: Scale,
  ema: Activity,
  prompts: TextQuote,
  model: Box,
  adapter: Layers3,
  new_lora: Layers3,
  layers: Frame,
  layer_group: GitBranch,
  train_stage: ListOrdered,
  lora_init: Spline,
  calibration: Activity,
  batch: Boxes,
  value: Binary,
  subset: Database,
  slider: SlidersHorizontal,
  dataset: Settings2,
  data_stage: Rows3,
  data_schedule: ListOrdered,
  optimizer: SlidersHorizontal,
  runtime: Cpu,
  output: PackageOpen,
  checkpoint: History,
  sample: Scan,
  state: History,
  weights: FileInput,
  train: Workflow,
  chart: ChartSpline,
  grad_monitor: ChartLine,
  comparison: ChartNoAxesCombined,
  validation: TestTubeDiagonal,
  gallery: Images,
  artifacts: Boxes,
  unknown: GitBranch,
}
const palette = [
  ['model base dit text_encoder tokenizer vae', '#5140af', '#b5a8ff'],
  [
    'adapter adapted new_lora group layer_group train_stage layers lora_init calibration',
    '#6932a7',
    '#d3a6ff',
  ],
  [
    'subset slider dataset data data_stage data_schedule scheduled_data caption augment buckets validation preview statistics',
    '#006497',
    '#82d3ff',
  ],
  [
    'optimizer runtime cache precision dtypes kernels schedule warmup update_limits batch value muon_kernel transfer',
    '#985316',
    '#f6bc80',
  ],
  [kernelKinds.join(' '), '#985316', '#f6bc80'],
  ['output artifacts', '#926000', '#ffd16b'],
  ['checkpoint', '#00766b', '#58d8cb'],
  ['sample prompts gallery previews', '#ae3562', '#ffabba'],
  ['noise loss ema grad_monitor metrics chart comparison plan_preview', '#006862', '#71d9ce'],
]
const colors = new Map(
  palette.flatMap(([keys, light, dark]) => keys.split(' ').map((key) => [key, [light, dark]] as const)),
)
export const color = (k: string) => {
  const dark = theme.value === 'dark'
  return colors.get(k)?.[dark ? 1 : 0] ?? (dark ? '#93acff' : '#002fa7')
}
export const localSocketY = (n: Block, side: 'in' | 'out', index: number, id?: string) => {
  if (id === 'value' && side === 'in') return n.folded ? 3 : 23
  if (n.folded) {
    if (n.kind === 'train') return side === 'in' ? 6 + index * 3.5 : 6 + index * 7
    if (n.kind === 'sample' && side === 'in') return 14 + index * 20
    if (side === 'in' && n.kind === 'new_lora') return 10 + index * 8
    if (side === 'in' && n.kind === 'model') return 9 + index * 10
    if (side === 'in' && n.kind === 'kernels') return 8 + index * 8
    if (side === 'in' && n.kind === 'runtime') return 6.5 + index * 5
    if (side === 'in' && ['statistics', 'dataset'].includes(n.kind)) return 9 + index * 15
    if (side === 'in' && n.kind === 'optimizer') return 9 + index * 10
    if (side === 'in' && ['subset', 'precision'].includes(n.kind)) return 12 + index * 14
    if (side === 'in' && n.kind === 'schedule') return 18
    return 24
  }
  if (n.kind === 'train') return 67 + index * (side === 'in' ? 23 : 26)
  if (side === 'in' && n.kind === 'runtime') return 56 + index * 20
  if (side === 'in' && n.kind === 'kernels') return 62 + index * 33
  if (side === 'in') return 68 + index * 36
  return 68
}
export const socketY = (n: Block, side: 'in' | 'out', index: number, id?: string) =>
  localSocketY(n, side, index, id) * cardScale(n)
export function pinAt(n: Block, spec: Spec, pin: Pin): Point {
  const sockets = (pin.side === 'in' ? spec?.inputs : spec?.outputs) ?? []
  return {
    x: n.x + (pin.side === 'in' ? 0 : width(n)),
    y:
      n.y +
      socketY(
        n,
        pin.side,
        Math.max(
          0,
          sockets.findIndex((p) => p.id === pin.id),
        ),
        pin.id,
      ),
  }
}
export function curve(a: Point, b: Point) {
  const delta = b.x - a.x
  const bend = delta < 0 ? Math.min(208, 62 + Math.sqrt(-delta) * 9) : Math.max(42, delta * 0.47)
  return `M${a.x},${a.y} C${a.x + bend},${a.y} ${b.x - bend},${b.y} ${b.x},${b.y}`
}
export function bounds(nodes: Block[]) {
  if (!nodes.length) return { x: 0, y: 0, w: 560, h: 380 }
  // The overview also reads this on each drag frame. Avoid temporary coordinate arrays.
  let x = Infinity,
    y = Infinity,
    right = -Infinity,
    bottom = -Infinity
  for (const n of nodes) {
    x = Math.min(x, n.x)
    y = Math.min(y, n.y)
    right = Math.max(right, n.x + width(n))
    bottom = Math.max(bottom, n.y + height(n))
  }
  return { x, y, w: right - x, h: bottom - y }
}
export const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v))
type Size = { w: number; h: number }
export function resizedView(nodes: Block[], v: View, old: Size, next: Size): View {
  if (!nodes.length || next.w <= 0 || next.h <= 0 || (old.w === next.w && old.h === next.h)) return v
  const box = bounds(nodes)
  // Auto-fit is implicit in existing files. Recognize it by geometry rather
  // than resetting the user's zoom when restoring a draft on a smaller screen.
  if (old.w > 0 && old.h > 0) {
    const expected = fitBounds(box, old.w, old.h)
    if (
      Math.abs(v.zoom - expected.zoom) < 0.0001 &&
      Math.abs(v.x - expected.x) < 0.5 &&
      Math.abs(v.y - expected.y) < 0.5
    ) {
      return fitBounds(box, next.w, next.h)
    }
  }
  function adjust(offset: number, low: number, extent: number, before: number, after: number) {
    if (before === after) return offset
    const space = before - extent * v.zoom,
      free = after - extent * v.zoom
    const start = offset + low * v.zoom
    // When the whole graph fits, preserve its position within the available
    // margins. For a zoomed-in view keep the same point under the center.
    if (space > 0 && free >= 0 && start >= 0 && start <= space) return (start / space) * free - low * v.zoom
    return offset + (after - before) / 2
  }
  return {
    zoom: v.zoom,
    x: adjust(v.x, box.x, box.w, old.w, next.w),
    y: adjust(v.y, box.y, box.h, old.h, next.h),
  }
}
export function fit(nodes: Block[], w: number, h: number): View {
  return fitBounds(bounds(nodes), w, h)
}
function fitBounds(box: ReturnType<typeof bounds>, w: number, h: number): View {
  const zoom = clamp(Math.min((w - 86) / box.w, (h - 106) / box.h), 0.15, 1.12)
  return { zoom, x: (w - box.w * zoom) / 2 - box.x * zoom, y: (h - box.h * zoom) / 2 - box.y * zoom - 10 }
}
// A training graph has a wide fan of inputs. Stagger the last few cards in
// port order so their curves have a clear path into the input side of the run.
function singleRun(w: Graph): Block[] | undefined {
  const byKind = new Map<string, Block>(),
    sets: Block[] = []
  for (const n of w.nodes) {
    if (n.kind === 'subset' || n.kind === 'slider') {
      sets.push(n)
      continue
    }
    if (byKind.has(n.kind)) return
    byKind.set(n.kind, n)
  }
  // The layer picker and model both feed the same LoRA. Keep the downstream
  // training controls in socket order, below the three long incoming curves.
  const layered = [
    'model',
    'layers',
    'new_lora',
    'dataset',
    'output',
    'optimizer',
    'runtime',
    'batch',
    'train',
  ]
  const sampling = byKind.has('sample') && byKind.has('prompts')
  if (
    sets.length === 1 &&
    byKind.size === layered.length + (sampling ? 2 : 0) &&
    layered.every((k) => byKind.has(k))
  ) {
    const columns = [
      [0, ['model', 'layers', 'subset']],
      [0, ['new_lora', 'dataset', 'optimizer', 'runtime', 'batch']],
      [290, sampling ? ['train', 'prompts'] : ['train']],
      [290, sampling ? ['output', 'sample'] : ['output']],
    ] as const
    const slots = new Map<string, Point>()
    columns.forEach(([start, kinds], i) => {
      let y: number = start
      for (const kind of kinds) {
        const card = kind === 'subset' ? sets[0] : byKind.get(kind)!
        slots.set(card.id, { x: [0, 305, 665, 1025][i], y })
        y += height({ ...card, folded: false }) + 32
      }
    })
    return w.nodes.map((n) => ({ ...n, ...slots.get(n.id) }))
  }
  if (!sets.length || !['train', 'model', 'adapter', 'dataset', 'output'].every((k) => byKind.has(k)))
    return
  const lower = [
    'optimizer',
    'runtime',
    'state',
    'weights',
    'batch',
    'noise',
    'loss',
    'ema',
    'grad_monitor',
  ].filter((k) => byKind.has(k))
  const extra = lower.length
  if (extra > 6) return
  // Keep common templates in four columns, including the save destination.
  // The long wire from the first lower card runs below the dataset and above
  // the next card, leaving the runtime controls visible at normal zoom.
  const compact = extra <= 4
  const expanded = extra === 6
  const lanes = 4
  const spacing = expanded ? 280 : 305
  const shift = sets.length > 1 || extra < 2 ? 1 : 0
  const trainColumn = Math.max(extra ? 3 : 2, shift + Math.min(extra, lanes))
  const trainX = compact ? 665 : trainColumn * spacing + (expanded ? 75 : 58)
  const places = new Map<string, Point>()
  function put(kind: string, x: number, y: number) {
    const n = byKind.get(kind)
    if (n) places.set(n.id, { x, y })
  }
  put('model', compact ? 0 : spacing, 0)
  put('adapter', compact ? spacing : 2 * spacing, 0)
  put('dataset', spacing, 235)
  const trainY = compact && extra >= 2 ? 300 : Math.min(265, 115 + extra * 60)
  put('train', trainX, trainY)
  sets.forEach((n, i) => places.set(n.id, { x: 0, y: 235 + i * 238 }))
  const offsetFirst = sets.length === 1 && extra >= 2
  let nextY = offsetFirst ? 590 : 453
  lower.forEach((kind, i) => {
    if (compact) {
      if (offsetFirst && !i) put(kind, 0, 235 + height({ ...sets[0], folded: false }) + 30)
      else {
        put(kind, spacing, nextY)
        nextY += Math.max(240, height(byKind.get(kind)!) + 30)
      }
      return
    }
    const col = Math.min(i, lanes - 1)
    const baseline = expanded ? 458 : shift ? 452 : 477
    const stagger = expanded ? 86 : 96
    put(kind, (shift + col) * spacing, baseline + col * stagger + (i - col) * 235)
  })
  put('prompts', trainX, trainY + height(byKind.get('train')!) + 38)
  const views = ['output', 'checkpoint', 'sample', 'chart', 'gallery', 'artifacts'].filter((k) =>
    byKind.has(k),
  )
  let resultY = Math.max(0, trainY - 105 * (views.length - 1))
  for (const kind of views) {
    put(kind, trainX + 360, resultY)
    resultY += height(byKind.get(kind)!) + 34
  }
  if (places.size === w.nodes.length) return w.nodes.map((n) => ({ ...n, ...places.get(n.id) }))
}
export function layout(w: Graph): Block[] {
  const one = singleRun(w)
  if (one) {
    if (!one.some((n) => cardScale(n) > 1 || width(n) > defaultCardWidth(n))) return one
    // Keep the template's columns and socket order, opening up only the
    // gaps that larger cards no longer fit. singleRun returns fresh blocks.
    const columns = new Map<number, Block[]>()
    for (const n of one) {
      if (!columns.has(n.x)) columns.set(n.x, [])
      columns.get(n.x)!.push(n)
    }
    let left = 0
    for (const [x, column] of [...columns].sort(([a], [b]) => a - b)) {
      let top = 0
      for (const n of column.sort((a, b) => a.y - b.y)) {
        n.x = Math.max(x, left)
        n.y = Math.max(n.y, top)
        top = n.y + height(n) + 24
      }
      left = column[0].x + Math.max(...column.map(width)) + 54
    }
    return one
  }
  const withGroups = w.nodes.some((n) => n.kind === 'layer_group')
  // A direct kernel belongs immediately to the left of training acceleration.
  // Shared kernels feeding a legacy chain must stay upstream of that chain.
  const runtimes = new Set(w.nodes.filter((n) => n.kind === 'runtime').map((n) => n.id))
  const nested = new Set(
    w.edges.filter((e) => directKernel(e.port) && !runtimes.has(e.target)).map((e) => e.source),
  )
  const operatorKinds = ' ' + kernelKinds.join(' ')
  const order = [
    'value',
    'dtypes warmup' + operatorKinds,
    'dit text_encoder tokenizer vae caption augment kernels' + (withGroups ? ' layers' : ''),
    'model lora_init calibration ' +
      (withGroups ? 'layer_group' : 'layers') +
      ' subset slider buckets validation schedule update_limits muon_kernel cache precision transfer' +
      operatorKinds,
    'new_lora adapter dataset optimizer runtime state weights noise loss ema batch grad_monitor',
    'data_stage',
    'data_schedule',
    'statistics train prompts preview',
    'output checkpoint sample chart gallery artifacts plan_preview comparison',
  ]
  let x = 0
  const positioned = new Map<string, Block>()
  for (const col of [...order, '?']) {
    const kinds = col.split(' ')
    const items =
      col === '?'
        ? w.nodes.filter((n) => !positioned.has(n.id))
        : kinds.flatMap((k) =>
            w.nodes.filter(
              (n) => n.kind === k && (!directKernel(k) || nested.has(n.id) === kinds.includes('dtypes')),
            ),
          )
    if (!items.length) continue
    const h = items.reduce((sum, n) => sum + height(n) + 42, 0)
    let y = Math.round((660 - h) / 2)
    for (const n of items) {
      positioned.set(n.id, { ...n, x, y })
      y += height(n) + 42
    }
    x += Math.max(...items.map(width)) + 102
  }
  // A statistics node can consume both the dataset and its model's tokenizer.
  // Route the longer base cable through the gap below the first adapter.
  const stats = w.nodes.filter((n) => n.kind === 'statistics')
  const base = stats.length === 1 && w.edges.find((e) => e.target === stats[0].id && e.port === 'base')
  if (base) {
    const src = positioned.get(base.source),
      dst = positioned.get(base.target)
    const cards = [...positioned.values()]
    if (src && dst && src.kind === 'model') {
      const middle = cards.filter((n) => n.x > src.x && n.x < dst.x)
      if (middle.length && middle.every((n) => n.x === middle[0].x)) {
        const line = middle[0].y + height(middle[0]) + 21
        const shiftSource = line - src.y - socketY(src, 'out', 0)
        const shiftTarget = line - dst.y - socketY(dst, 'in', 1)
        for (const card of cards) {
          if (card.x === src.x) card.y += shiftSource
          if (card.x === dst.x) card.y += shiftTarget
        }
      }
    }
  }
  return w.nodes.map((n) => positioned.get(n.id)!)
}
