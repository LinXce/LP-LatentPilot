import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { api, ApiError, snapshot } from '../client'
import { watchVisibility } from '../visibility'
import type { Params, PromptRow } from '../flow/types'
import { requestSnapshot } from './history'
import { activeCount } from './state'
import { lookup } from './assets'
import type { Artifact } from './protocol'
import type { SamplingRun, SamplingSession } from './samplingSession'
import {
  type TrialPlan,
  type Trial,
  type Quote,
  trialInputs,
  trialPath,
  weightsForTrial,
  strengthsFrom,
  invalidPlan,
  singlePlan,
  cost,
  isBusy,
} from './trialPlan'

type Recent = { id: string; created: number }
type Inputs = {
  exports: Artifact[]
  sample?: Params
  recent: Recent[]
  base: boolean
  active?: string
  unavailable?: string
  missing?: Artifact[]
  error?: string
}

async function inputs(id: string, signal: AbortSignal): Promise<Inputs> {
  if (!id) {
    const history = await api<Pick<Inputs, 'recent' | 'active'>>(trialPath(''), undefined, true, signal)
    return { exports: [], base: true, ...history }
  }
  const path = '/runs/' + encodeURIComponent(id)
  if (snapshot.value.capabilities.features.includes('sampling_inputs'))
    return api<Inputs>(path + '/sampling', undefined, true, signal)
  // Older engines only support sampling with a verified export.
  const [files, record, recent] = await Promise.all([
    lookup(id, signal),
    requestSnapshot(id, signal).catch(() => undefined),
    api<Recent[]>(path + '/trials', undefined, true, signal),
  ])
  return {
    exports: files.exports,
    sample: record ? (record.config.sample ?? {}) : undefined,
    recent,
    base: false,
    error: record ? undefined : tx('无法读取原任务参数，可查看已有的生成记录'),
  }
}

export function useSamplingTask(session: SamplingSession, run?: SamplingRun) {
  const runId = run?.id ?? ''
  const path = trialPath(runId)
  const files = shallowRef<Artifact[]>([])
  const missing = shallowRef<Artifact[]>([])
  const unavailable = ref('')
  const fields = computed(() => {
    const key = run ? run.base_model + '/' + run.adapter : session.local.baseModel + '/lora'
    return snapshot.value.catalogs[key]?.fields ?? {}
  })
  const single = computed(() => session.mode === 'single')
  const draft = computed(() => (run ? session.draft : session.local))
  const saved = shallowRef<PromptRow[]>([])
  const recent = shallowRef<Recent[]>([])
  const base = ref(false),
    loading = ref(true),
    pending = ref(false),
    error = ref('')
  const confirm = shallowRef<{ plan: TrialPlan; quote: Quote }>()
  const view = shallowRef<Trial>()
  const busy = computed(() => isBusy(view.value))
  const locked = computed(() => loading.value || pending.value || busy.value)
  const plan = computed<TrialPlan | undefined>(() => {
    const d = draft.value
    if (!d) return
    const inputs = single.value
      ? singlePlan(d.sample, d.asset, d.strength)
      : { assets: d.ids, strengths: strengthsFrom(d.strengths), baseline: d.baseline, sample: d.sample }
    return run ? inputs : { ...inputs, model: session.local.model, device: session.local.device }
  })
  const count = computed(() => (plan.value ? cost(plan.value) : 0))
  const issue = computed(() => {
    const p = plan.value
    if (!p) return ''
    if (!run) {
      if (session.local.modelIssue) return session.local.modelIssue
      if (!p.model) return tx('请从模型管理选择底模')
      if (p.assets.length !== new Set(p.assets).size) return tx('请移除重复的文件')
    } else if (p.assets.some((id) => !files.value.some((f) => id === f.id)))
      return tx('原权重已不可用，请重新选择')
    if (!p.assets.length && (!single.value || !base.value)) return tx('请选择权重')
    const message = invalidPlan(p, fields.value)
    return single.value ? message.replace(/^第 1 条 · /, '') : message
  })
  let visible = false,
    timer: number | undefined,
    revision = 0
  let reading: AbortController | undefined
  const request = new AbortController()
  const signal = () => AbortSignal.any([request.signal, AbortSignal.timeout(20000)])
  function stopPolling() {
    window.clearTimeout(timer)
    reading?.abort()
    reading = undefined
  }
  function poll(delay = 1000) {
    stopPolling()
    const current = view.value
    if (!visible || !current || !busy.value || pending.value || request.signal.aborted) return
    timer = window.setTimeout(async () => {
      const task = (reading = new AbortController())
      try {
        const progress = await api<Partial<Trial>>(
          path + '/' + current.id + '?progress=true',
          undefined,
          true,
          AbortSignal.any([signal(), task.signal]),
        )
        if (reading !== task) return
        if (progress.id !== current.id || progress.run !== runId) throw Error(tx('采样记录与任务不符'))
        // The immutable plan may contain 64 long prompts. Only merge progress.
        view.value = { ...current, ...progress }
        error.value = ''
      } catch (e) {
        if (reading !== task) return
        error.value = String(e)
        if (e instanceof ApiError && [404, 422].includes(e.status)) {
          // A failed worker may leave no report after the service restarts.
          // Stop asking for a missing job and let the user return to the form.
          view.value = undefined
          session.result = undefined
          recent.value = recent.value.filter((r) => r.id !== current.id)
        }
      } finally {
        if (reading === task) poll(error.value ? 4000 : 1000)
      }
    }, delay)
  }
  const unlisten = watchVisibility((shown) => {
    visible = shown
    if (shown) poll(0)
    else stopPolling()
  })
  async function open(id: string, source: 'history' | 'compare' | 'restore' = 'history') {
    if (!id || busy.value || pending.value) return
    pending.value = true
    error.value = ''
    const turn = ++revision
    try {
      const result = await api<Trial>(path + '/' + encodeURIComponent(id), undefined, true, signal())
      if (turn !== revision) return
      if (result.id !== id || result.run !== runId) throw Error(tx('采样记录与任务不符'))
      // A recent single sample must not redirect the queue's comparison shortcut.
      if (source === 'compare' && result.count === 1 && !isBusy(result)) {
        session.result = undefined
        return
      }
      if (result.count > 1) session.mode = 'compare'
      else if (source === 'history' || (!result.plan.assets.length && source !== 'compare'))
        session.mode = 'single'
      view.value = result
      session.result = result.id
      confirm.value = undefined
    } catch (e) {
      if (turn === revision) error.value = String(e)
    } finally {
      if (turn === revision) {
        pending.value = false
        poll()
      }
    }
  }
  async function load() {
    loading.value = true
    error.value = ''
    try {
      const data = await inputs(runId, signal())
      if (request.signal.aborted) return
      files.value = weightsForTrial(data.exports)
      unavailable.value = data.unavailable ?? ''
      missing.value = data.missing ?? []
      base.value = data.base
      recent.value = data.recent
      if (data.sample) {
        const initial = trialInputs(data.sample)
        saved.value = initial.saved
        const asset = files.value[0]?.id ?? ''
        if (session.draft) {
          const valid = new Set(files.value.map((f) => f.id))
          session.draft.ids = session.draft.ids.filter((id) => valid.has(id))
        }
        session.draft ??= {
          sample: initial.sample,
          asset,
          strength: 1,
          ids: asset ? [asset] : [],
          strengths: '1',
          baseline: false,
        }
      } else if (run) session.draft = undefined
      const latest = session.result === 'latest'
      const id = data.active ?? (latest ? recent.value[0]?.id : session.result)
      if (id) await open(id, latest && !single.value ? 'compare' : 'restore')
      else session.result = undefined
      if (data.error && !error.value) error.value = data.error
    } catch (e) {
      if (!request.signal.aborted) error.value = String(e)
    } finally {
      loading.value = false
    }
  }
  onMounted(load)
  onBeforeUnmount(() => {
    revision++
    request.abort()
    stopPolling()
    unlisten()
  })
  // Clear a rejected preview when the user edits its inputs, without a deep
  // watcher over all prompts while generating or viewing history.
  const rejected = ref(false)
  watch(
    () => (rejected.value ? plan.value : undefined),
    (_, prior) => {
      if (prior && rejected.value && !pending.value) {
        rejected.value = false
        error.value = ''
      }
    },
    { deep: true, flush: 'sync' },
  )
  async function preview() {
    if (!plan.value || locked.value || issue.value || activeCount.value || confirm.value) return
    pending.value = true
    rejected.value = false
    error.value = ''
    try {
      const chosen: TrialPlan = JSON.parse(JSON.stringify(plan.value))
      const quote = await api<Quote>(path + '/preview', chosen, true, signal())
      if (quote.count !== cost(chosen)) throw Error(tx('出图数量已变化，请重新核对'))
      confirm.value = { plan: chosen, quote }
    } catch (e) {
      if (request.signal.aborted) return
      if (run && e instanceof ApiError && e.status === 409) {
        pending.value = false
        await load()
        if (unavailable.value || missing.value.length || view.value) return
      }
      error.value = errorMessage(e)
      rejected.value = true
    } finally {
      pending.value = false
    }
  }
  async function start() {
    if (!confirm.value || locked.value || activeCount.value) return
    error.value = ''
    pending.value = true
    // If navigation races with the reply, the next visit recovers the job
    // from the service. Never repeat an ambiguous submission automatically.
    session.result = 'latest'
    try {
      const current = await api<Trial>(
        path,
        { plan: confirm.value.plan, confirm: confirm.value.quote.confirm },
        false,
        signal(),
      )
      if (request.signal.aborted) return
      recent.value = [{ id: current.id, created: current.created }, ...recent.value].slice(0, 50)
      view.value = current
      session.result = current.id
      confirm.value = undefined
    } catch (e) {
      if (!request.signal.aborted) {
        confirm.value = undefined
        pending.value = false
        session.result = undefined
        await load()
        if (!view.value) error.value = String(e)
      }
    } finally {
      pending.value = false
      poll()
    }
  }
  async function cancel() {
    if (!busy.value || pending.value || !view.value) return
    pending.value = true
    error.value = ''
    stopPolling()
    try {
      view.value = await api<Trial>(path + '/' + view.value.id + '/cancel', {}, false, signal())
    } catch (e) {
      error.value = String(e)
    } finally {
      pending.value = false
      poll()
    }
  }
  function reset() {
    if (locked.value) return
    const d = draft.value
    if (view.value && d) {
      const copy: TrialPlan = JSON.parse(JSON.stringify(view.value.plan))
      const ids = run ? copy.assets.filter((k) => files.value.some((f) => f.id === k)) : copy.assets
      if (!run && copy.model && copy.device) {
        session.local.model = copy.model
        session.local.baseModel = view.value.source?.base_model
        session.local.device = copy.device
        session.local.modelIssue = ''
        if (ids.length && !session.local.ids.includes(ids[0])) session.local.ids = [ids[0]]
      }
      if (copy.sample.prompts.length === 1 && view.value.count === 1) {
        // A single request intentionally omits the rest of the comparison draft.
        copy.sample.prompts.push(...d.sample.prompts.slice(1))
      } else {
        d.ids = ids
        d.strengths = copy.strengths.join(', ')
        d.baseline = copy.baseline
      }
      d.asset = ids[0] ?? ''
      d.strength = copy.strengths[0] ?? 1
      d.sample = copy.sample
    }
    rejected.value = false
    error.value = ''
    session.result = undefined
    confirm.value = undefined
    view.value = undefined
  }
  watch(
    single,
    () => {
      if (!locked.value) reset()
    },
    { flush: 'sync' },
  )
  return {
    single,
    draft,
    files,
    missing,
    unavailable,
    base,
    recent,
    saved,
    loading,
    pending,
    error,
    confirm,
    view,
    busy,
    locked,
    count,
    issue,
    retry: () => (rejected.value ? preview() : load()),
    open,
    preview,
    start,
    cancel,
    reset,
  }
}
