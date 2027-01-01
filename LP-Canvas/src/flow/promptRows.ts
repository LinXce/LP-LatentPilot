import { tx } from '../i18n/core.ts'
import type { Field, PromptList, PromptRow, Value } from './types.ts'

export const promptKey = 'sample.prompts'
export function validPrompt(row: unknown): row is PromptRow {
  if (typeof row !== 'object' || !row || Array.isArray(row)) return false
  const item = row as Partial<PromptRow>
  return (
    Object.keys(row).length === 3 &&
    typeof item.prompt === 'string' &&
    Number.isSafeInteger(item.width) &&
    Number.isSafeInteger(item.height)
  )
}
export function promptList(value: Value | undefined): PromptList {
  return Array.isArray(value)
    ? value.filter((item): item is PromptRow | string => typeof item === 'string' || validPrompt(item))
    : []
}
// Image metadata indexes the original list. Never filter or reindex it for comparisons.
export function promptTextAt(value: Value | undefined, index: number | undefined) {
  if (!Array.isArray(value) || index == null) return
  const row = value[index]
  return typeof row === 'string' ? row : validPrompt(row) ? row.prompt : undefined
}
export function promptError(row: string | PromptRow, fields: Record<string, Field>) {
  const text = typeof row === 'string' ? row : row.prompt
  if (!text.trim() || text.includes('\0')) return tx('请填写提示词')
  if (typeof row === 'string') return
  for (const key of ['width', 'height'] as const) {
    const field = fields['sample.' + key]
    const min = field?.minimum ?? 64,
      max = field?.maximum ?? 2048,
      stride = field?.multiple_of ?? 16
    if (!Number.isSafeInteger(row[key]) || row[key] < min || row[key] > max || row[key] % stride)
      return tx(
        '{0}应在 {1}–{2} 之间，且为 {3} 的倍数',
        key === 'width' ? tx('宽度') : tx('高度'),
        min,
        max,
        stride,
      )
  }
}
