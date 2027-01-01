// Shared with the standalone monitor, which must not load Vue or the editor.
export type Design = 'classic' | 'minimal'

export function readDesign(raw: string | null): Design {
  return raw === 'minimal' ? raw : 'classic'
}
