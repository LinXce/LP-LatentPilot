import { reactive } from 'vue'
import type { Run } from './protocol'
import type { ModelChoice, SampleForm } from './trialPlan'
import type { Item } from '../library/state'

export type SamplingMode = 'single' | 'compare'
export type SamplingRun = Pick<Run, 'id' | 'name' | 'adapter' | 'base_model' | 'directory'>
export type SamplingDraft = {
  sample: SampleForm
  asset: string
  strength: number
  ids: string[]
  strengths: string
  baseline: boolean
}
export type LocalDraft = SamplingDraft & {
  model?: ModelChoice
  baseModel?: string
  modelIssue?: string
  device: 'cuda' | 'cpu'
}
export type SamplingSession = {
  local: LocalDraft
  mode: SamplingMode
  run?: SamplingRun
  draft?: SamplingDraft
  result?: string
  search: string
}

// Retain local inputs separately from the last shortcut. Reports and image bytes
// belong only to the mounted workspace, never to the workflow or local storage.
export function samplingSession() {
  return reactive<SamplingSession>({
    mode: 'single',
    search: '',
    local: {
      asset: '',
      ids: [],
      baseline: true,
      strength: 1,
      strengths: '0.6, 1',
      device: 'cuda',
      sample: {
        prompts: [{ prompt: '', width: 1024, height: 1024 }],
        negative_prompt: '',
        steps: 20,
        seed: 42,
        guidance: 3,
      },
    },
  })
}
export function chooseModel(local: LocalDraft, item: Item, group: number) {
  local.model = { id: item.id, revision: item.revision, group }
  local.baseModel = String(item.info.base_model)
  local.modelIssue = item.issues.find((i) => (i.index ?? 0) === group)?.message
}
export function selectRun(session: SamplingSession, run?: SamplingRun) {
  if (run && session.run?.id === run.id) return
  session.run = run && {
    id: run.id,
    name: run.name,
    adapter: run.adapter,
    base_model: run.base_model,
    directory: run.directory,
  }
  session.result = run && session.mode === 'compare' ? 'latest' : undefined
  session.draft = undefined
}
