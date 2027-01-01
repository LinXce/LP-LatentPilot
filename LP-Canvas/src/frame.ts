// Collapse previews, never commits. Flush at a gesture boundary or cancel on disposal.
type Clock = Pick<Window, 'requestAnimationFrame' | 'cancelAnimationFrame'>

export function frameTask<T = void>(apply: (value: T) => void, clock: Clock = window) {
  let id: number | undefined
  let next: T | undefined
  function run() {
    const value = next as T
    id = next = undefined
    apply(value)
  }
  return {
    schedule(value: T) {
      next = value
      id ??= clock.requestAnimationFrame(run)
    },
    flush() {
      if (id === undefined) return
      clock.cancelAnimationFrame(id)
      run()
    },
    cancel() {
      if (id !== undefined) clock.cancelAnimationFrame(id)
      id = next = undefined
    },
  }
}
