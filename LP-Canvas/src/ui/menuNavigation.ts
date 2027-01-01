export function tabIndex(key: string, current: number, count: number) {
  if (!count) return
  switch (key) {
    case 'ArrowLeft':
      return (current + count - 1) % count
    case 'ArrowRight':
      return (current + 1) % count
    case 'Home':
      return 0
    case 'End':
      return count - 1
  }
}

// Menus can contain hidden responsive commands or only disabled actions.
export function moveMenuFocus(
  e: KeyboardEvent,
  root: HTMLElement,
  selector = 'button:enabled',
  beforeFirst?: HTMLElement,
) {
  if (
    e.defaultPrevented ||
    e.isComposing ||
    e.keyCode === 229 ||
    e.altKey ||
    e.metaKey ||
    e.ctrlKey ||
    e.shiftKey
  )
    return
  if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return
  if ((e.key === 'Home' || e.key === 'End') && e.target instanceof HTMLInputElement) return
  // Read layout only for candidates on the way to the next visible item.
  // A long path list normally needs one bounds check per arrow press.
  const items = Array.from(root.querySelectorAll<HTMLElement>(selector))
  const current = items.indexOf(e.target as HTMLElement)
  const step = e.key === 'ArrowUp' || e.key === 'End' ? -1 : 1
  const fromEdge = current < 0 || e.key === 'Home' || e.key === 'End'
  let i = fromEdge ? (step > 0 ? -1 : items.length) : current
  for (let scanned = 0; scanned < items.length; scanned++) {
    i += step
    const backToSearch = i < 0 && beforeFirst
    i = (i + items.length) % items.length
    const next = backToSearch || items[i]
    if (next.closest('[inert]') || !next.getClientRects().length) continue
    e.preventDefault()
    e.stopPropagation()
    next.focus()
    break
  }
}
