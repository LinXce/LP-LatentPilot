import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { computed, onScopeDispose, ref, shallowRef } from 'vue'
import { api, notify, snapshot } from '../client'
import { doc, edit, readonly, select } from '../flow/editor'
import { exchange } from '../flow/documents'
import { engineFlow } from '../flow/outputLinks'
import { applyTrial, tuningContext, type Tuning, type Strategy, type BatchGoal } from '../flow/tuning'
import { policyOf, type AccelerationPlan } from '../flow/acceleration'
import type { Block, Workflow } from '../flow/types'

// Narrowing the workspace can unmount an inspector or a node editor. Keep
// the dialog alive until it is closed or the current workflow changes.
export const tuningNode = shallowRef<Block>()
export function openTuning(node: Block) {
  tuningNode.value = node
}
export function closeTuning() {
  tuningNode.value = undefined
}

function payload(flow: Workflow, target: string) {
  const cap = snapshot.value.capabilities
  return { flow: engineFlow(exchange({ ...flow, target }, cap.engine_version), cap), target }
}

export async function previewPlan(flow: Workflow, target: string) {
  const result = await api<{ acceleration?: AccelerationPlan }>(
    '/tuning/plan',
    payload(flow, target),
    false,
  )
  return result.acceleration
}

const finished = (job: Tuning) => ['complete', 'failed', 'canceled'].includes(job.phase)
function cancel(id: string) {
  return api('/tuning/' + id + '/cancel', {}, false)
}

export function useTuning(host: Block, close: () => void) {
  const base = shallowRef(doc.value)
  const baseline = shallowRef<AccelerationPlan>()
  const context = computed(() => tuningContext(base.value, host, snapshot.value, baseline.value))
  const job = shallowRef<Tuning>()
  const error = ref('')
  const running = ref(false)
  const saving = ref(false)
  const stopping = ref(false)
  const fast = ref(false)
  const fourBit = ref(false)
  const multiBucket = ref(false)
  const optimize = ref(false)
  const search = ref<'operators' | 'batch'>('operators')
  const effectiveBatch = ref(context.value.effectiveBatch)
  const goal = ref<BatchGoal>('balanced')
  const profile = ref(false)
  const batch = computed(() => context.value.canBatch && search.value === 'batch')
  const invalidBatch = computed(
    () =>
      batch.value &&
      (!Number.isInteger(effectiveBatch.value) || effectiveBatch.value < 2 || effectiveBatch.value > 64),
  )
  const selected = ref<Strategy>()
  let disposed = false
  const target = context.value.target?.id
  const planning = ref(false)
  if (
    target &&
    policyOf(host) !== 'custom' &&
    snapshot.value.capabilities.features.includes('acceleration_policy')
  ) {
    planning.value = true
    void previewPlan(base.value, target)
      .then((result) => {
        if (!disposed) baseline.value = result
      })
      .catch((e) => {
        if (!disposed) error.value = errorMessage(e)
      })
      .finally(() => {
        planning.value = false
      })
  }
  let timer: ReturnType<typeof setTimeout> | undefined
  let wake: (() => void) | undefined
  onScopeDispose(() => {
    disposed = true
    clearTimeout(timer)
    wake?.()
    if (running.value && job.value && !finished(job.value)) void cancel(job.value.id).catch(() => {})
  })
  async function start(refresh = false) {
    const target = context.value.target?.id
    if (planning.value || running.value || saving.value || !target || readonly.value || invalidBatch.value)
      return
    if (doc.value !== base.value) {
      error.value = tx('工作流已变化，请重新打开本机测速。')
      return
    }
    running.value = true
    error.value = ''
    stopping.value = false
    job.value = undefined
    selected.value = undefined
    try {
      let status = await api<Tuning>(
        '/tuning',
        {
          ...payload(base.value, target),
          fast: !batch.value && fast.value,
          four_bit: !batch.value && fourBit.value,
          refresh,
          ...(batch.value ? { effective_batch: effectiveBatch.value, goal: goal.value } : {}),
          ...(context.value.canProfile && profile.value ? { profile: true } : {}),
          ...(!batch.value && context.value.canOptimize && optimize.value ? { optimize: true } : {}),
          ...(context.value.multiBucket && multiBucket.value ? { multi_bucket: true } : {}),
        },
        false,
      )
      if (disposed) {
        await cancel(status.id)
        return
      }
      job.value = status
      if (stopping.value) await cancel(status.id)
      while (!finished(status)) {
        if (disposed) return
        await new Promise<void>((resolve) => {
          wake = resolve
          timer = setTimeout(resolve, 550)
        })
        if (disposed) return
        status = await api<Tuning>('/tuning/' + status.id)
        if (disposed) return
        job.value = status
      }
      if (status.phase === 'complete') selected.value = status.recommended ?? undefined
    } catch (e) {
      if (job.value && !finished(job.value)) void cancel(job.value.id).catch(() => {})
      error.value = errorMessage(e)
    } finally {
      running.value = false
      stopping.value = false
    }
  }
  async function stop() {
    if (stopping.value || !running.value) return
    stopping.value = true
    try {
      if (job.value) await cancel(job.value.id)
    } catch (e) {
      stopping.value = false
      error.value = errorMessage(e)
    }
  }
  const trial = computed(() => job.value?.results?.find((r) => r.id === selected.value))
  const plan = computed(() => {
    const candidate = trial.value
    if (!candidate || !job.value || candidate.id === 'current' || job.value.phase !== 'complete') return
    try {
      if (base.value !== doc.value || readonly.value) throw Error(tx('工作流已变化，请重新打开本机测速。'))
      return {
        change: applyTrial(
          base.value,
          host,
          job.value.target,
          snapshot.value,
          candidate,
          job.value.acceleration,
        ),
      }
    } catch (e) {
      return { error: errorMessage(e) }
    }
  })
  async function apply() {
    const change = plan.value?.change,
      status = job.value
    if (!change || saving.value || running.value || !status) return
    saving.value = true
    error.value = ''
    try {
      const { nodes, edges } = change
      const checked = await api<{ valid: boolean }>('/tuning/' + status.id + '/validate', {
        ...payload({ ...base.value, nodes, edges }, status.target),
        candidate: selected.value,
      })
      if (disposed) return
      if (!checked.valid || doc.value !== base.value || readonly.value)
        throw Error(tx('工作流已变化，请重新测速。'))
      if (edit({ nodes, edges })) {
        close()
        if (change.runtime !== host.id) select(change.runtime)
        notify(tx('已应用测速设置，可撤销。工作流尚未保存。'))
      }
    } catch (e) {
      error.value = errorMessage(e)
    } finally {
      saving.value = false
    }
  }
  return {
    context,
    planning,
    baseline,
    job,
    fast,
    fourBit,
    multiBucket,
    optimize,
    search,
    batch,
    effectiveBatch,
    goal,
    profile,
    invalidBatch,
    selected,
    trial,
    plan,
    error,
    running,
    stopping,
    saving,
    start,
    stop,
    apply,
  }
}
