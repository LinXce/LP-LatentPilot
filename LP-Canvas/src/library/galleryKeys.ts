import { nextTick, type Ref } from 'vue'
import type { useGallery } from './gallery'

type Controls = Pick<ReturnType<typeof useGallery>, 'page' | 'index' | 'busy' | 'viewer' | 'flip'> & {
  grid: Ref<HTMLElement | undefined>
}

function columns(root: HTMLElement) {
  // Responsive CSS uses auto-fill. Measure only the first row, only for
  // vertical navigation, so a resize never leaves an outdated column count.
  const first = root.firstElementChild as HTMLElement | null
  if (!first) return 1
  let count = 1
  for (let el = first.nextElementSibling; el instanceof HTMLElement; el = el.nextElementSibling) {
    if (el.offsetTop !== first.offsetTop) break
    count++
  }
  return count
}

export function useGalleryKeys({ grid, page, index, busy, viewer, flip }: Controls) {
  function focusPhoto() {
    grid.value
      ?.querySelector<HTMLButtonElement>('.gallery-select[aria-pressed="true"]')
      ?.focus({ preventScroll: true })
  }
  async function closeViewer() {
    viewer.value = false
    await nextTick()
    // A new page may have removed the button that opened the viewer.
    if (document.activeElement === document.body || grid.value?.contains(document.activeElement))
      focusPhoto()
  }
  async function navigate(e: KeyboardEvent) {
    const root = grid.value,
      data = page.value
    if (
      !root ||
      !data ||
      e.isComposing ||
      e.defaultPrevented ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.shiftKey
    )
      return
    if (!(e.target instanceof HTMLElement) || !e.target.matches('.gallery-select')) return
    const from = index.value
    const last = data.items.length - 1
    let next = from
    switch (e.key) {
      case 'Home':
        next = 0
        break
      case 'End':
        next = last
        break
      case 'ArrowLeft':
        next--
        break
      case 'ArrowRight':
        next++
        break
      case 'ArrowUp':
        next = Math.max(0, from - columns(root))
        break
      case 'ArrowDown':
        next = Math.min(last, from + columns(root))
        break
      case 'PageUp':
        next = -1
        break
      case 'PageDown':
        next = last + 1
        break
      case 'Enter':
        e.preventDefault()
        if (!busy.value && !e.repeat) viewer.value = true
        return
      default:
        return
    }
    e.preventDefault()
    if (busy.value || next === from) return
    if (next < 0 || next > last) {
      const loading = flip(next < 0 ? -1 : 1, next < 0)
      if (!loading) return
      root.focus({ preventScroll: true })
      await loading
    } else index.value = next
    await nextTick()
    // Never steal focus from a subsequent click, another gallery or a dialog.
    if (
      root === grid.value &&
      !viewer.value &&
      (document.activeElement === root || document.activeElement === e.target)
    )
      focusPhoto()
  }
  return { navigate, closeViewer }
}
