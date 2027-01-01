import { tx } from '../i18n/core.ts'
import { api } from '../http'
import { waitForVisibility } from '../visibility'
import type { Check } from './checkReport'
import type { Capabilities, Workflow } from './types'

type Input = { flow: Workflow; target: string; scope: string; batch?: boolean }

export async function requestCheck(
  input: Input,
  service: Capabilities,
  signal: AbortSignal,
  progress: (report: Check) => void,
): Promise<Check> {
  signal.throwIfAborted()
  // Let creation return its id even if the dialog closes mid-request. Without
  // it we could only stop polling and the engine would keep reading the model.
  const retry = !input.batch
  const { id } = await api<{ id: string }>('/checks', input, retry, AbortSignal.timeout(30000))
  if (typeof id !== 'string' || !/^[\w-]{1,96}$/.test(id) || (input.batch && !/^[a-f0-9]{32}$/.test(id)))
    throw Error(tx('未收到有效的预检编号，请重新预检。'))
  const path = '/checks/' + id
  let finished = false
  try {
    while (true) {
      if (document.hidden) await waitForVisibility(signal)
      signal.throwIfAborted()
      const data = await api<Check>(
        path,
        undefined,
        retry,
        AbortSignal.any([signal, AbortSignal.timeout(30000)]),
      )
      signal.throwIfAborted()
      if (
        data?.id !== id ||
        data.scope !== input.scope ||
        !['checking', 'failed', 'blocked', 'ready', 'download'].includes(data.state) ||
        (data.target !== undefined && data.target !== input.target) ||
        ((data.state === 'ready' || data.state === 'download') &&
          (data.error || (input.scope === 'train' && data.target !== input.target)))
      )
        throw Error(tx('预检结果与所选任务不一致，请重新预检。'))
      if (data.state !== 'checking') {
        finished = true
        return data
      }
      progress(data)
      await new Promise((done) => setTimeout(done, input.batch ? 350 : 450))
    }
  } finally {
    if (!finished && service.features.includes('cancel_check')) {
      // Never use an id from a mismatched status response. Older services
      // keep their existing expiration behavior.
      void api(path + '/cancel', {}, false, AbortSignal.timeout(3000)).catch(() => {})
    }
  }
}
