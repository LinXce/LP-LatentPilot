import { tx } from '../i18n/core.ts'
import { blank, newBlock } from '../flow/graph.ts'
import { promptError, promptKey, promptList } from '../flow/promptRows.ts'
import type { Field, PromptRow, Workflow } from '../flow/types.ts'

export const negativeKey = 'sample.negative_prompt'
export type PromptSet = { rows: PromptRow[]; negative?: string }
export type PromptEdit = { id: string; revision: number; name: string; flow: Workflow; size?: Size }
export type ApplyPrompts = (set: PromptSet, append: boolean) => boolean
export type Size = Pick<PromptRow, 'width' | 'height'>
export const fallbackSize: Size = { width: 1024, height: 1024 }

export function fromPreset(flow: Workflow, size = fallbackSize): PromptSet {
  const params = flow.nodes[0].params
  const rows = promptList(params[promptKey]).map((row) =>
    typeof row === 'string' ? { prompt: row, ...size } : { ...row },
  )
  const negative = params[negativeKey]
  return { rows, negative: typeof negative === 'string' ? negative : undefined }
}

export function templateBody(name: string, set: PromptSet, edit?: PromptEdit) {
  const flow = edit?.flow ?? blank(name)
  const node = flow.nodes[0] ?? newBlock('prompts', 0, 0, {}, 'prompts')
  const params = { ...node.params }
  // A generic node preset can include a seed. Keep it on edit, never import it into another session.
  if (set.rows.length) {
    // Renaming a legacy preset must not freeze its inherited size.
    const original = promptList(node.params[promptKey])
    const size = edit?.size ?? fallbackSize
    params[promptKey] = set.rows.map((row, i) =>
      original[i] === row.prompt && row.width === size.width && row.height === size.height
        ? row.prompt
        : { ...row },
    )
  } else delete params[promptKey]
  if (set.negative) params[negativeKey] = set.negative
  else delete params[negativeKey]
  return {
    kind: 'preset',
    name,
    payload: { ...flow, name, nodes: [{ ...node, params }] },
    ...(edit ? { id: edit.id, revision: edit.revision } : {}),
  }
}

export function promptProblem(set: PromptSet, fields: Record<string, Field>) {
  if (set.negative?.includes('\0')) return tx('负向提示词含有无效字符')
  if (!set.rows.length && !set.negative?.trim()) return tx('至少填写一条正向或负向提示词')
  for (let i = 0; i < set.rows.length; i++) {
    const error = promptError(set.rows[i], fields)
    if (error) return tx('第 {0} 条提示词 · {1}', i + 1, error)
  }
}

export function splitLines(text: string, size: Size) {
  return text
    .split(/\r\n?|\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((prompt) => ({ prompt, width: size.width, height: size.height }))
}
