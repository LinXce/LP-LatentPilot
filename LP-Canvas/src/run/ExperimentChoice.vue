<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref, shallowRef, watch } from 'vue'
import { api } from '../http'
import { requestSnapshot } from './history'
import { readMetrics } from './curveHistory'
import { statuses, type Run, type History } from './protocol'
import type { Experiment } from './experiments'
import type { Block } from '../flow/types'

const props = defineProps<{ workflow: string; tasks: Block[]; lane: 0 | 1; refresh: number }>()
const emit = defineEmits<{ change: [experiment?: Experiment] }>()
const label = props.lane ? 'B' : 'A'
const task = ref((props.tasks[props.lane] ?? props.tasks[0])?.id ?? '')
const page = ref(0),
  limit = 25
const rows = shallowRef<Run[]>([]),
  total = ref(0),
  chosen = ref(''),
  error = ref(''),
  loading = ref(false)
function requestSignal(cancel: AbortController) {
  return AbortSignal.any([cancel.signal, AbortSignal.timeout(20000)])
}
watch(task, () => {
  page.value = 0
})
watch(
  [task, page, () => props.refresh],
  async ([branch, index], _, onCleanup) => {
    const cancel = new AbortController()
    onCleanup(() => cancel.abort())
    loading.value = true
    error.value = ''
    const prev = chosen.value
    chosen.value = ''
    rows.value = []
    emit('change')
    try {
      const query = new URLSearchParams({
        limit: String(limit),
        offset: String(index * limit),
        compact: 'true',
      })
      if (branch) {
        query.set('workflow', props.workflow)
        query.set('target', branch)
      }
      const data = await api<History>('/runs?' + query, undefined, true, requestSignal(cancel))
      if (cancel.signal.aborted) return
      rows.value = data.runs
      total.value = data.total
      const usePrevious = props.lane === 1 && props.tasks.length <= 1 && data.runs.length > 1
      chosen.value = (data.runs.find((r) => r.id === prev) ?? data.runs[usePrevious ? 1 : 0])?.id ?? ''
    } catch (e) {
      if (!cancel.signal.aborted) error.value = String(e)
    } finally {
      if (!cancel.signal.aborted) loading.value = false
    }
  },
  { immediate: true },
)
watch(chosen, async (id, _, onCleanup) => {
  emit('change')
  if (!id) return
  const cancel = new AbortController()
  onCleanup(() => cancel.abort())
  error.value = ''
  loading.value = true
  try {
    const signal = requestSignal(cancel)
    const path = '/runs/' + encodeURIComponent(id)
    const [row, snapshot] = await Promise.all([
      api<Run>(path, undefined, true, signal),
      requestSnapshot(id, signal),
    ])
    const { points, traces } = await readMetrics(row, signal)
    if (!cancel.signal.aborted) emit('change', { row, snapshot, points, validation: traces.validation })
  } catch (e) {
    if (!cancel.signal.aborted) error.value = String(e)
  } finally {
    if (!cancel.signal.aborted) loading.value = false
  }
})
</script>
<template>
  <div class="experiment-choice" :class="{ second: lane }">
    <div class="branch-choice">
      <strong>{{ label }}</strong>
      <select v-model="task" :aria-label="tx('{0} 训练分支', label)">
        <option v-for="n in tasks" :value="n.id" :key="n.id">
          {{ n.label || tx('训练任务') }} · {{ n.id.slice(0, 12) }}
        </option>
        <option value="">{{ tx('全部历史任务') }}</option>
      </select>
    </div>
    <select v-model="chosen" :aria-label="tx('{0} 运行记录', label)" :disabled="!rows.length">
      <option v-if="!rows.length" value="">
        {{ loading ? tx('读取中…') : tx('暂无记录，请先提交训练') }}
      </option>
      <option v-for="row in rows" :key="row.id" :value="row.id">
        {{ row.name }} · {{ row.id.slice(0, 8) }} · {{ statuses[row.status] }} ·
        {{ new Date(row.created * 1000).toLocaleString() }}
      </option>
    </select>
    <div class="flex-row" v-if="total > limit || page">
      <button :disabled="page === 0 || loading" @click="page--">{{ tx('上一页') }}</button>
      {{ page + 1 }} / {{ Math.ceil(total / limit) }}
      <button :disabled="(page + 1) * limit >= total || loading" @click="page++">{{ tx('下一页') }}</button>
    </div>
    <p v-if="error" class="error">{{ error }}</p>
    <span v-else-if="loading" role="status">{{ tx('正在读取提交快照与曲线…') }}</span>
  </div>
</template>
<style scoped>
.experiment-choice {
  min-width: 0;
  display: grid;
  gap: 8px;
  align-content: start;
  --color: var(--a);
}
.experiment-choice.second {
  --color: var(--warn);
}
.branch-choice {
  display: flex;
  gap: 10px;
  align-items: center;
}
strong {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--color);
  font-family: var(--mono);
  font-size: 16px;
}
strong::after {
  content: '';
  border-bottom: 2px solid currentColor;
  width: 26px;
}
.second strong::after {
  border-bottom-style: dashed;
}
select {
  width: 100%;
  min-width: 0;
  max-width: 100%;
  text-overflow: ellipsis;
  padding: 6px 8px;
  font-size: 13px;
}
.flex-row,
span {
  font-size: 12px;
  color: var(--muted);
}
</style>
