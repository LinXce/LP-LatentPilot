import { tx } from '../i18n/core.ts'
import { computed, shallowRef } from 'vue'
import { online, snapshot } from '../client'
import type { Params } from '../flow/types'

export interface WeightSource {
  reference?: 'local'
  run?: string
  asset?: string
  filename?: string
  ref?: string
  model?: Params
  title?: string
}
export interface Layer {
  prefix: string
  name?: string
  adapter: string
  style: string
  rank: number | null
  alpha: number | null
  factor: number | null
  stages?: number
  shape?: number[]
  expected?: number[]
  dtypes: string[]
  matched: boolean
  comfy: boolean
  issues: string[]
}
export interface WeightReport {
  filename: string
  sha256: string
  signature: string
  bytes: number
  model: {
    target: string
    reference: 'run' | 'standard' | 'local'
    basis: 'metadata' | 'layers' | 'family' | 'unknown'
    candidates: string[]
    declared: string
    inferred: string
    family_only: boolean
  }
  adapter: string
  status: 'unknown' | 'incompatible' | 'review' | 'match'
  compatible: boolean
  matched: number
  comfy: number
  dora?: number
  tensors: number
  layers: Layer[]
  metadata: Record<string, string>
  errors: string[]
  notes: string[]
  unknown_count: number
  unknown_keys: string[]
  conversions: Record<string, number>
  initialization?: { compatible: boolean; detail: string }
}
export const source = shallowRef<WeightSource>()
export const available = computed(
  () => online.value && snapshot.value.capabilities.features.includes('weight_inspection'),
)
export const models = computed(() => snapshot.value.capabilities.components.base_models ?? [])
export function modelName(key: string) {
  return models.value.find((m) => m.id === key)?.label || key || tx('尚未识别')
}
export function inspectWeights(options: WeightSource) {
  if (available.value) source.value = { ...options }
}
