import { onBeforeUnmount, onMounted, useTemplateRef } from 'vue'
import type { Point } from '../flow/types'
import { dismissOutside } from './menuDismiss'
import { moveMenuFocus } from './menuNavigation'

// These menus are teleported to the top level. Measure the unanimated layout
// once, keeping an edge free for focus rings in narrow windows.
export function useContextMenu(anchor: () => HTMLElement | Point, dismiss: () => void) {
  const root = useTemplateRef<HTMLElement>('menuRoot')
  let opener: HTMLElement | null
  let remove: (() => void) | undefined
  function release() {
    remove?.()
    remove = undefined
    window.removeEventListener('blur', outside)
    window.removeEventListener('resize', outside)
  }
  function outside() {
    release()
    dismiss()
  }
  function close() {
    outside()
    if (opener?.isConnected) opener.focus({ preventScroll: true })
  }
  function navigate(e: KeyboardEvent) {
    if (e.isComposing || e.altKey || e.metaKey || e.ctrlKey) return
    if (e.key === 'Escape' || e.key === 'Tab') {
      e.preventDefault()
      close()
    } else if (root.value) moveMenuFocus(e, root.value)
  }
  onMounted(() => {
    const menu = root.value!
    const origin = anchor()
    opener =
      origin instanceof HTMLElement
        ? origin
        : document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null
    const at = origin instanceof HTMLElement ? origin.getBoundingClientRect() : origin
    const x = at.x
    const y = at instanceof DOMRect ? at.bottom + 5 : at.y
    const above = (at instanceof DOMRect ? at.top - 5 : y) - menu.offsetHeight
    const maxLeft = innerWidth - menu.offsetWidth - 6
    const maxTop = innerHeight - menu.offsetHeight - 6
    const up = y > maxTop && above >= 6
    const left = x > maxLeft && !(at instanceof DOMRect) ? x - menu.offsetWidth : x
    menu.style.left = Math.max(6, Math.min(left, maxLeft)) + 'px'
    menu.style.top = Math.max(6, Math.min(up ? above : y, maxTop)) + 'px'
    if (up) menu.style.setProperty('--dy', '4px')
    // Offline menus may consist entirely of unavailable commands. Focus the
    // container itself so Escape and Tab still reach the menu in that state.
    const first = menu.querySelector<HTMLElement>('button:enabled') ?? menu
    first.focus({ preventScroll: true })
    remove = dismissOutside(root, outside)
    window.addEventListener('blur', outside)
    window.addEventListener('resize', outside)
  })
  onBeforeUnmount(release)
  return { close, navigate }
}
