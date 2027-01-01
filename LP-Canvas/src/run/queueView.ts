import { onWatcherCleanup, watch, type Ref } from 'vue'
import { api } from '../http'
import { errorMessage } from '../format'
import { runs } from './state'

// Call inside the view's watcher. A new view/search replaces its predecessor,
// but a queue tick in the same view must let a slow read finish. Collapse
// intervening ticks and annotation changes into one subsequent refresh.
export function followQueueView<T>(
  path: string,
  receive: (value: T) => void,
  error: Ref<string>,
  delay = 0,
) {
  const request = new AbortController()
  let reading = false
  let again = false
  let timer = window.setTimeout(read, delay)
  async function read() {
    timer = 0
    if (reading) {
      again = true
      return
    }
    reading = true
    try {
      const value = await api<T>(
        path,
        undefined,
        true,
        AbortSignal.any([request.signal, AbortSignal.timeout(10000)]),
      )
      if (request.signal.aborted) return
      error.value = ''
      receive(value)
    } catch (e) {
      if (!request.signal.aborted) error.value = errorMessage(e)
    } finally {
      reading = false
      if (again && !request.signal.aborted) {
        again = false
        timer = window.setTimeout(read, 0)
      }
    }
  }
  const stop = watch(runs, () => {
    if (!timer) void read()
  })
  onWatcherCleanup(() => {
    stop()
    clearTimeout(timer)
    request.abort()
  })
}
