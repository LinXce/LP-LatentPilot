import type { Policy } from './acceleration.ts'
import type { DatasetEdit } from './datasetEdits.ts'
export type Scalar = string | number | boolean
export type PromptRow = { prompt: string; width: number; height: number }
export type PromptList = (string | PromptRow)[]
export type BlockRate = { start: number; end: number; ratio: number }
export type Value = Scalar | string[] | number[] | PromptList | DatasetEdit[] | BlockRate[]
export type Params = Record<string, Value>
export interface Point {
  x: number
  y: number
}
export interface View extends Point {
  zoom: number
}
export interface Origin {
  run_id: string
  asset: string
  sha256: string
  step: number
  ema: boolean
}
export interface Block extends Point {
  id: string
  kind: string
  version: number
  params: Params
  acceleration?: Policy
  label?: string
  origin?: Origin
  dataset_id?: string
  group?: string
  bundle?: { name: string; compact: boolean; fields: string[] }
  folded?: boolean
  card_scale?: number
  card_width?: number
  card_rows?: number | 'all'
  drafts?: Record<string, Params>
  inactive?: Params
  subset_keys?: Record<string, string[]>
  subset_list?: boolean
  subset_defaults?: Params
}
export interface Link {
  source: string
  out: string
  target: string
  port: string
}
export interface Workflow {
  format: number
  id: string
  revision: number
  name: string
  target: string
  nodes: Block[]
  edges: Link[]
  view?: View
  viewport?: { w: number; h: number }
  note?: string
  canvas?: string
  engine?: string
  from_run?: string
}
export interface Socket {
  module?: boolean
  id: string
  types: string[]
  label: string
  required: boolean
  many: boolean
}
export interface Spec {
  fields?: string[]
  module?: { host: string; hosts?: string[]; fields: string[] }
  strategies?: Policy[]
  title: string
  version: number
  inputs: Socket[]
  outputs: Socket[]
}
export interface Field {
  default: Value
  detail: string
  type: 'str' | 'int' | 'float' | 'list' | 'bool'
  owner: string
  path: boolean
  choices: Scalar[]
  minimum: number | null
  maximum: number | null
  multiple_of: number | null
  required: boolean
  editorOnly?: boolean
  editorLabel?: string
}
export interface Catalog {
  engine_version: string
  base_model: string
  adapter: string
  fields: Record<string, Field>
  compatibility: { requirements: { when: Params; requires: Params; detail: string }[] }
}
export interface ProjectionSchema {
  depth: number
  targets: Record<string, string[]>
  sizes: Record<string, [number, number]>
  modulation?: [number, number]
}
export interface ModelInfo {
  id: string
  label: string
  architecture: string
  projections?: ProjectionSchema
}
export interface Capabilities {
  api: number
  workflow: number
  engine_version: string
  catalog_revisions?: Record<string, string>
  nodes: Record<string, Spec>
  components: { base_models?: ModelInfo[]; compatibility: { base_model: string; adapter: string }[] }
  features: string[]
  picker?: boolean
  workflow_folder?: boolean
  output_folder?: boolean
  model_manager?: boolean
  quantization_modes?: string[]
  text_quantization_modes?: string[]
  closing?: boolean
  limits: { nodes: number; edges: number }
}
export interface Snapshot {
  capabilities: Capabilities
  catalogs: Record<string, Catalog>
}
export interface Place {
  id: string
  name: string
  ref: string
  role: string
  path: string
  available: boolean
  relocated?: Record<string, string>
}
export interface Pin {
  node: string
  id: string
  side: 'in' | 'out'
}
export type Issue = { message: string; code?: string; node?: string; field?: string; port?: string }
