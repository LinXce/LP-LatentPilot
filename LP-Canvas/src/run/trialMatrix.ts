import type { Artifact } from './protocol.ts'
import type { Trial } from './trialPlan.ts'

export interface TrialRow {
  asset: string
  file?: Artifact
  ordinal: number
  cells: (number | undefined)[]
}
export interface TrialMatrix {
  prompt: number
  baseline: boolean
  reference?: number
  strengths: number[]
  rows: TrialRow[]
}

// Image indices address the original report and favorite API. Never derive an
// image index from a sorted table position, even when every image has arrived.
export function trialMatrices(
  view: Trial,
  files: Map<string, Artifact>,
  prompt: number | 'favorites',
): TrialMatrix[] {
  const favorite = prompt === 'favorites'
  const byPrompt = new Map<number, Map<string, Map<number, number>>>()
  const marked = new Set(view.favorites)
  view.images.forEach((image, index) => {
    if (favorite ? !marked.has(index) : image.prompt !== prompt) return
    const variant = view.variants[image.slot]
    if (!variant) return
    if (!byPrompt.has(image.prompt)) byPrompt.set(image.prompt, new Map())
    const byAsset = byPrompt.get(image.prompt)!
    if (!byAsset.has(variant.asset)) byAsset.set(variant.asset, new Map())
    byAsset.get(variant.asset)!.set(variant.strength, index)
  })
  const weights = view.plan.assets.map((asset, index) => ({
    asset,
    file: files.get(asset),
    ordinal: index + 1,
  }))
  weights.sort(
    (a, b) =>
      (a.file?.step ?? Infinity) - (b.file?.step ?? Infinity) ||
      Number(!!a.file?.ema) - Number(!!b.file?.ema) ||
      a.ordinal - b.ordinal,
  )
  const ordered = [...view.plan.strengths].sort((a, b) => a - b)
  const prompts = favorite ? [...byPrompt.keys()].sort((a, b) => a - b) : [prompt]
  return prompts.map((position) => {
    const group = byPrompt.get(position)
    const reference = group?.get('')?.get(0)
    const visible = favorite ? weights.filter((w) => group?.has(w.asset)) : weights
    const strengths = favorite
      ? ordered.filter((n) => visible.some((w) => group?.get(w.asset)?.has(n)))
      : ordered
    // For a directional sweep, put the shared reference between the two
    // endpoints. Keep its original image index for stars and full-size preview.
    const baseline = favorite ? reference != null : view.plan.baseline
    const inline = baseline && strengths[0] < 0 && strengths.at(-1)! > 0
    const columns = inline ? [...strengths, 0].sort((a, b) => a - b) : strengths
    return {
      prompt: position,
      baseline: baseline && !inline,
      reference,
      strengths: columns,
      rows: visible.map((w) => ({
        ...w,
        cells: columns.map((n) => (n === 0 ? reference : group?.get(w.asset)?.get(n))),
      })),
    }
  })
}
