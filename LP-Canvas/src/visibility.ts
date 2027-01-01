// Explicit pagehide also covers navigation into the browser's back/forward cache.
export function watchVisibility(change: (visible: boolean) => void) {
  let visible: boolean | undefined
  function update(next: boolean) {
    if (visible === next) return
    visible = next
    change(next)
  }
  const read = () => update(!document.hidden)
  const hide = () => update(false)
  document.addEventListener('visibilitychange', read)
  window.addEventListener('pagehide', hide)
  window.addEventListener('pageshow', read)
  read()
  return () => {
    document.removeEventListener('visibilitychange', read)
    window.removeEventListener('pagehide', hide)
    window.removeEventListener('pageshow', read)
  }
}

export function waitForVisibility() {
  if (!document.hidden) return
  return new Promise<void>((resolve) => {
    function resume() {
      if (document.hidden) return
      document.removeEventListener('visibilitychange', resume)
      resolve()
    }
    document.addEventListener('visibilitychange', resume)
  })
}
