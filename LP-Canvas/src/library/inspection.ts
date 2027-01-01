import { tx } from '../i18n/core.ts'
import { computed, shallowReactive, ref, onScopeDispose, watch } from 'vue'
import { api, ApiError } from '../http'
import { available, message, type Item } from './state'
import { datasetResource } from './subsets'
import type { PresetKind } from './bindings'
import type { Params } from '../flow/types'

export type Inspection = { kind: PresetKind; payload: Params; row?: Item; index?: number }
type Report = {
  missing?: string[]
  parts?: Record<string, number>
  files?: Record<string, string[]>
  missing_bytes?: number
  images?: number
  caption_format?: string
}
type Result = { report?: Report; error?: string }

export function useInspection(props: Readonly<Inspection>) {
  const busy = ref(false),
    batch = ref(false),
    scanningAll = ref(false),
    interruption = ref<{ cancelled: true } | { cancelled: false; error: string }>()
  const entries = computed(() => props.row?.collection?.entries ?? [])
  const index = computed(() => props.index ?? 0)
  const results = shallowReactive(new Map<number, Result>())
  const current = computed(() => results.get(index.value))
  const invalid = computed(
    () =>
      new Set(
        props.row?.issues.flatMap((i) =>
          i.index === undefined ? entries.value.map((_, n) => n) : [i.index],
        ),
      ),
  )
  const summary = computed(() => {
    let images = 0
    const failed: number[] = []
    for (const [i, { report, error }] of results) {
      if (error || report?.missing?.length) failed.push(i)
      else images += report?.images ?? 0
    }
    return { images, failed, done: results.size }
  })
  let task: AbortController | undefined
  function cancel() {
    if (busy.value) interruption.value = { cancelled: true }
    task?.abort()
    task = undefined
    busy.value = false
  }
  function reset() {
    cancel()
    batch.value = false
    interruption.value = undefined
    results.clear()
  }
  onScopeDispose(reset)
  // Changing the selected alternative is local. Editing a form or refreshing a
  // record invalidates every report, including responses still in flight.
  watch(() => props.row ?? props.payload, reset, { flush: 'sync' })
  async function check(all = false) {
    if (busy.value) return
    if (all) reset()
    batch.value ||= all
    interruption.value = undefined
    scanningAll.value = all
    const request = (task = new AbortController())
    busy.value = true
    const jobs = all ? entries.value.map((_, i) => i) : [index.value]
    try {
      for (const i of jobs) {
        if (invalid.value.has(i)) {
          results.set(i, { error: tx('路径失效') })
          continue
        }
        results.delete(i)
        const params = entries.value[i]?.params ?? props.payload
        const payload = props.kind === 'dataset' ? datasetResource(params) : params
        try {
          // LP-Trainer admits one inventory operation at a time. Stop on
          // cancellation rather than dispatching the remaining inspections.
          const report = await api<Report>(
            '/library/inspect',
            { kind: props.kind, payload },
            true,
            AbortSignal.any([request.signal, AbortSignal.timeout(180000)]),
          )
          if (request !== task) return
          results.set(i, { report })
        } catch (e) {
          if (request !== task) return
          // A bad path only affects this entry. Service contention, timeouts
          // or disconnection affect the entire batch and must not fan out.
          if (!available.value || !(e instanceof ApiError) || e.status !== 422) {
            interruption.value = { cancelled: false, error: message(e) }
            return
          }
          results.set(i, { error: message(e) })
        }
      }
    } finally {
      if (request === task) {
        busy.value = false
        task = undefined
      }
    }
  }
  return {
    entries,
    index,
    current,
    invalid,
    busy,
    batch,
    scanningAll,
    interruption,
    summary,
    check,
    cancel,
  }
}
