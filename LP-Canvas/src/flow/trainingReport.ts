export interface SourceUse {
  index: number
  name: string
  files: number
  validation: number
  variants: number
  repeats: number
  repeats_max?: number
  raw: number
  per_epoch: number
  uncertain: boolean
  remaining: number
  estimated: boolean
}

export interface ResolutionUse {
  width: number
  height: number
  raw: number
  preserve_raw?: number
  batches: number
  kept: number
  dropped: number
}

interface Projection {
  name: string
  trainable: number
  factor?: number
}
export interface LayerRange {
  index: number
  block_ratio?: number
  group_index?: number
  blocks: number[]
  projections: Projection[]
  rank: number
  alpha: number
  scale: number
  trainable: number
  learning_rate: number
  next_lr: number
}
export interface LayerReport {
  depth: number
  names: string[]
  next_step: number
  method: 'lora' | 'lokr'
  up_lr_ratio: number
  dora_lr_ratio?: number
  stage?: { index: number; blocks: number[]; projections: string[]; modulation: boolean }
  ranges: LayerRange[]
}

export function layerMatrix(plan: LayerReport) {
  const owners = new Map<string, { group: LayerRange; projection: Projection }>()
  const active = new Set<number>()
  for (const group of plan.ranges) {
    for (const layer of group.blocks) {
      active.add(layer)
      for (const projection of group.projections) {
        owners.set(layer + '/' + projection.name, { group, projection })
      }
    }
  }
  const rows = plan.names.map((name, row) => ({
    name,
    cells: Array.from({ length: plan.depth }, (_, layer) => ({
      row,
      name,
      layer,
      ...owners.get(layer + '/' + name),
    })),
  }))
  return { rows, count: active.size }
}

export interface PreviousSettings {
  id: string
  name: string
  status: string
  updated: number
  changed_model: boolean
  changed_data: boolean
  changed_groups: boolean
  changed_stages?: boolean
  changes: { key: string; before_key?: string; before: unknown; after: unknown }[]
}
