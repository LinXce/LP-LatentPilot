import { tx } from '../i18n/core.ts'
import { computed, ref, watch, type Ref } from 'vue'
import { nodeSearch } from '../flow/nodeSearch'
import { groups } from '../flow/visual'
import { snapshot, specs } from '../client'

const matchesNode = computed(() => nodeSearch(snapshot.value))

// Library and quick add share ordering, including any newer engine-only kinds.
export function nodeSections(query: string, candidates = Object.keys(specs.value)) {
  const matches = matchesNode.value
  const remaining = new Set(candidates.filter((kind) => matches(kind, query)))
  const sections = groups
    .map(({ name, kinds }) => ({ name, kinds: kinds.filter((k) => remaining.delete(k)) }))
    .filter((g) => g.kinds.length)
  if (remaining.size) sections.push({ name: tx('其他节点'), kinds: [...remaining] })
  return sections
}

// Keep browsing independent from the canvas selection, content and undo stack.
export function useNodeBrowse(search: Ref<string>, dismiss?: () => void) {
  const preview = ref('')
  watch(search, () => {
    preview.value = ''
  })
  function browse(e: KeyboardEvent) {
    if (e.isComposing || e.keyCode === 229) {
      // Enter and Escape belong to the IME while choosing a candidate.
      e.stopPropagation()
      return
    }
    const root = e.currentTarget,
      target = e.target
    if (!(root instanceof HTMLElement) || !(target instanceof HTMLElement)) return
    const input = target instanceof HTMLInputElement
    if (!input && ['Backspace', 'Delete'].includes(e.key)) {
      e.preventDefault()
      e.stopPropagation()
      return
    }
    if (e.key === 'Escape' && (dismiss || preview.value || (input && search.value))) {
      e.preventDefault()
      e.stopPropagation()
      if (!dismiss && !preview.value) search.value = ''
      preview.value = ''
      dismiss?.()
      return
    }
    if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
    if (!input && e.repeat && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault()
      return
    }
    if (input && e.key === 'Enter') {
      e.preventDefault()
      const first = root.querySelector<HTMLElement>('.choice-name')
      if (first) {
        preview.value = first.closest<HTMLElement>('.entry')?.dataset.kind ?? ''
        first.focus({ preventScroll: true })
      }
      return
    }
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
    const edge = target.closest('.choice-add') ? '.choice-add' : '.choice-name'
    const buttons = Array.from(root.querySelectorAll<HTMLButtonElement>(edge))
    const i = buttons.indexOf(target as HTMLButtonElement)
    if (!buttons.length || (!input && i < 0)) return
    e.preventDefault()
    const next = e.key === 'ArrowDown' ? i + 1 : input ? buttons.length - 1 : i - 1
    if (next < 0 || next >= buttons.length) root.querySelector('input')?.focus()
    else buttons[next].focus()
  }
  return { preview, browse }
}
