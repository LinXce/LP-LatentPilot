import { tx } from '../i18n/core.ts'
import { methodNames, type AdapterId } from '../flow/methods.ts'
import type { Params, PromptRow, Field } from '../flow/types.ts'
import { promptList, promptError } from '../flow/promptRows.ts'
import type { Artifact } from './protocol.ts'
export interface SampleForm {
  prompts: PromptRow[]
  negative_prompt: string
  steps: number
  seed: number
  guidance: number
}
export type ModelChoice = { id: string; revision: number; group: number }
export type LocalWeight = {
  name: string
  adapter: AdapterId
  layers: number
  step: number
  ema: boolean
}
export type LocalSource = {
  name: string
  base_model: string
  group: string
  weights: Record<string, LocalWeight>
}
export interface TrialPlan {
  model?: ModelChoice
  device?: 'cpu' | 'cuda'
  assets: string[]
  strengths: number[]
  sample: SampleForm
  baseline: boolean
}
export type Variant = { asset: string; strength: number }
export type Quote = {
  source?: LocalSource
  count: number
  iterations: number
  variants: Variant[]
  confirm: string
}
export type TrialImage = {
  slot: number
  prompt: number
  path: string
  seed: number
  width: number
  height: number
}
export const trialPath = (run: string) =>
  run ? '/runs/' + encodeURIComponent(run) + '/trials' : '/sampling'
export interface Trial {
  source?: LocalSource
  id: string
  run: string
  phase: string
  created: number
  directory: string
  error?: string
  warning?: string
  count: number
  plan: TrialPlan
  images: TrialImage[]
  favorites: number[]
  model_bytes?: number
  model_total?: number
  iteration?: number
  iterations?: number
  variants: Variant[]
}
export function trialInputs(p: Params) {
  const width = Number(p.width ?? 1024),
    height = Number(p.height ?? 1024)
  const saved = promptList(p.prompts).map((row) =>
    typeof row === 'string' ? { prompt: row, width, height } : { ...row },
  )
  const sample: SampleForm = {
    prompts: [saved[0] ? { ...saved[0] } : { prompt: '', width, height }],
    negative_prompt: String(p.negative_prompt ?? ''),
    steps: Number(p.steps ?? 12),
    seed: Number(p.seed ?? 42),
    guidance: Number(p.guidance ?? 1),
  }
  return { sample, saved }
}
export const isTrialWeight = (a: Artifact) => !!a.id && !!a.sha256 && !a.inspect_only
export const weightsForTrial = (items: Artifact[]) =>
  items.filter(isTrialWeight).sort((a, b) => b.step - a.step || Number(!!a.ema) - Number(!!b.ema))
export const strengthsFrom = (text: string) =>
  text
    .trim()
    .split(/[,，;；\s]+/)
    .filter(Boolean)
    .map(Number)
export function singlePlan(sample: SampleForm, asset: string, strength: number): TrialPlan {
  return {
    assets: asset ? [asset] : [],
    strengths: asset ? [strength] : [],
    baseline: !asset,
    sample: { ...sample, prompts: sample.prompts.slice(0, 1) },
  }
}
export const cost = (p: TrialPlan) =>
  (p.assets.length * p.strengths.length + Number(p.baseline)) * p.sample.prompts.length
export function invalidPlan(p: TrialPlan, fields: Record<string, Field>) {
  const s = p.sample
  const baseOnly = !p.assets.length && !p.strengths.length && p.baseline && s.prompts.length === 1
  if (!p.assets.length && !baseOnly) return tx('请选择至少一份权重')
  if (
    (!baseOnly && !p.strengths.length) ||
    p.strengths.some((n) => !Number.isFinite(n) || !n || Math.abs(n) > 100)
  )
    return tx('请填写非零强度，底模对照可单独勾选')
  if (new Set(p.strengths).size !== p.strengths.length) return tx('请移除重复的强度')
  if (s.negative_prompt.length > 16384 || s.negative_prompt.includes('\0'))
    return tx('请检查负向提示词的长度和内容')
  if (!s.prompts.length) return tx('请添加提示词')
  if (cost(p) > 64) return tx('一次最多生成 64 张，请分批对比')
  for (const [i, row] of s.prompts.entries()) {
    const message = promptError(row, fields)
    if (message) return tx('第 {0} 条 · {1}', i + 1, message)
  }
  if (!Number.isSafeInteger(s.steps) || s.steps < 1 || s.steps > 200)
    return tx('采样步数为 1 到 200 的整数')
  if (!Number.isSafeInteger(s.seed) || s.seed < 0 || s.seed + s.prompts.length > 2 ** 32)
    return tx('请核对起始种子及最后一条提示词的种子')
  if (!Number.isFinite(s.guidance) || s.guidance < 1 || s.guidance > 30) return tx('引导系数范围为 1 到 30')
  return ''
}
export const isBusy = (v?: Trial) => !!v && !['complete', 'failed', 'canceled'].includes(v.phase)
export const fileLabel = (a: Artifact) => tx('第 {0} 步 · {1}', a.step, a.ema ? 'EMA' : tx('普通'))
export function localLabel(item: LocalWeight) {
  return methodNames[item.adapter] + ' · ' + item.name.replace(/\.safetensors$/i, '')
}
export function variantLabel(m: Map<string, Artifact>, v: Variant, assets: string[], source?: LocalSource) {
  if (!v.asset) return tx('底模对照')
  const local = source?.weights[v.asset]
  if (local) return localLabel(local) + ' × ' + v.strength
  const item = m.get(v.asset)
  return (item ? fileLabel(item) : tx('历史权重 {0}', assets.indexOf(v.asset) + 1)) + ' × ' + v.strength
}
