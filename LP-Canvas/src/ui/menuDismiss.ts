import type { Ref } from 'vue'

// Register only while a popover is open. A pointer can move focus before Vue
// unmounts the popover, so dismiss it only once per opening.
export function dismissOutside(root: Readonly<Ref<HTMLElement | undefined | null>>, close: () => void) {
  function outside(e: Event) {
    if (root.value?.contains(e.target as Node)) return
    remove()
    close()
  }
  function remove() {
    document.removeEventListener('pointerdown', outside, true)
    document.removeEventListener('focusin', outside, true)
  }
  document.addEventListener('pointerdown', outside, true)
  document.addEventListener('focusin', outside, true)
  return remove
}
