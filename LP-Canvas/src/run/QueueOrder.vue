<script setup lang="ts">
import { uiLocale, tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch } from 'vue'
import { ChevronDown, ChevronUp, GripVertical, Timer } from '@lucide/vue'
import { api, notify, online } from '../client'
import { followQueueView } from './queueView'
import { observe, refresh } from './monitor'
import { duration, statuses, type Run } from './protocol'
import { actionPending, lost, target } from './state'

type Job = Pick<Run, 'id' | 'status' | 'name' | 'created' | 'adapter'>
interface Waiting extends Job {
  starts_at: number | null
  estimate: number | null
}
interface Queue {
  timestamp: number
  current?: Job
  paused: boolean
  held: boolean
  waiting: Waiting[]
}
const view = shallowRef<Queue>()
const dragging = ref('')
const over = ref('')
const error = ref('')
const saving = ref(false)
const disabled = computed(
  () => saving.value || actionPending.value || !online.value || lost.value || !!error.value,
)
const ordered = computed(() => view.value?.waiting.map((r) => r.id) ?? [])
const dragPosition = computed(() => ordered.value.indexOf(dragging.value))
const revision = ref(0)
watch(
  [revision, online, saving, dragging],
  () => {
    if (!online.value || saving.value || dragging.value) return
    followQueueView<Queue>(
      '/queue/plan',
      (data) => {
        view.value = data
      },
      error,
    )
  },
  { immediate: true },
)
function when(job: Waiting) {
  const queue = view.value!
  if (queue.paused) return tx('已暂停出队')
  if (queue.held) return tx('当前训练已暂停')
  if (job.starts_at == null) return tx('前序用时待定')
  if (job.starts_at <= queue.timestamp) return tx('准备开始')
  const date = new Date(job.starts_at * 1000)
  const today = date.toDateString() === new Date().toDateString()
  return tx(
    '预计 {0} 开始',
    date.toLocaleString(uiLocale(), {
      ...(!today ? ({ month: 'numeric', day: 'numeric' } as const) : {}),
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }),
  )
}
function drag(e: DragEvent, id: string) {
  if (disabled.value || !e.dataTransfer || ordered.value.length < 2) return e.preventDefault()
  e.dataTransfer.effectAllowed = 'move'
  e.dataTransfer.setData('text/plain', id)
  dragging.value = id
}
function clear() {
  dragging.value = ''
  over.value = ''
}
async function move(id: string, index: number) {
  clear()
  const expected = ordered.value
  const from = expected.indexOf(id)
  if (disabled.value || from < 0 || from === index || index < 0 || index >= expected.length) return
  const order = expected.slice()
  order.splice(from, 1)
  order.splice(index, 0, id)
  saving.value = true
  try {
    view.value = await api<Queue>('/queue/order', { expected, order }, true, AbortSignal.timeout(12000))
  } catch (e) {
    notify(e)
  } finally {
    saving.value = false
    revision.value++
    void refresh()
  }
}
</script>
<template>
  <div class="scroll queue-order" :aria-busy="saving">
    <p v-if="error" class="error">
      {{ error }}
      <button @click="revision++">{{ tx('重新读取') }}</button>
    </p>
    <p v-else-if="!view" class="tip">{{ tx('正在读取排队顺序…') }}</p>
    <template v-if="view">
      <button
        v-if="view.current"
        class="job"
        :data-run="view.current.id"
        :class="{ chosen: target?.id === view.current.id }"
        @click="observe(view.current.id)"
      >
        <div>
          <b>{{ view.current.name }}</b>
          <small class="running">{{ statuses[view.current.status] }}</small>
        </div>
      </button>
      <p v-if="!view.waiting.length" class="tip">{{ tx('没有等待中的训练任务。') }}</p>
      <template v-else>
        <div class="hint">
          <Timer :size="13" />
          {{ tx('等待 {0} 项 · 拖动或用 ↑ ↓ 排序', view.waiting.length) }}
        </div>
        <div
          v-for="(job, i) in view.waiting"
          :key="job.id"
          class="waiting"
          :data-waiting="job.id"
          :class="{
            chosen: target?.id === job.id,
            over: over === job.id,
            dragging: dragging === job.id,
            below: dragPosition < i,
          }"
          @dragover.prevent.stop="dragging && (over = job.id)"
          @drop.prevent.stop="move(dragging, i)"
          @keydown.alt.up.prevent="move(job.id, i - 1)"
          @keydown.alt.down.prevent="move(job.id, i + 1)"
        >
          <button
            class="drag"
            :title="tx('拖动调整顺序，也可用 Alt + ↑ / ↓')"
            :disabled="disabled || ordered.length < 2"
            draggable="true"
            :aria-label="tx('拖动排序 {0}', job.name)"
            @dragstart.stop="drag($event, job.id)"
            @dragend="clear"
          >
            <GripVertical :size="14" />
            {{ i + 1 }}
          </button>
          <button
            class="job"
            :data-run="job.id"
            :title="job.name + ' · ' + job.id"
            @click="observe(job.id)"
          >
            <div>
              <b>{{ job.name }}</b>
              <small>{{ job.id.slice(0, 7) }}</small>
            </div>
            <small>{{ when(job) }}</small>
            <small v-if="job.estimate">{{ tx('约需 {0}', duration(job.estimate)) }}</small>
          </button>
          <div class="move">
            <button
              :title="tx('上移')"
              :aria-label="tx('上移 {0}', job.name)"
              :disabled="disabled || !i"
              @click="move(job.id, i - 1)"
            >
              <ChevronUp :size="14" />
            </button>
            <button
              :title="tx('下移')"
              :aria-label="tx('下移 {0}', job.name)"
              :disabled="disabled || i === ordered.length - 1"
              @click="move(job.id, i + 1)"
            >
              <ChevronDown :size="14" />
            </button>
          </div>
        </div>
        <p class="hint">{{ tx('时间按当前进度和历史测速估算，缺少记录的准备、保存和采样耗时未计入。') }}</p>
      </template>
    </template>
  </div>
</template>
<style scoped>
.hint {
  color: var(--sub);
  display: flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  padding: 6px;
  line-height: 1.5;
}
.waiting {
  display: grid;
  align-items: center;
  grid-template-columns: auto minmax(0, 1fr) auto;
  border-block: 2px solid transparent;
}
.waiting.chosen {
  background: var(--active);
  color: var(--a);
}
.waiting.over {
  border-top-color: var(--a);
}
.waiting.over.below {
  border-color: transparent;
  border-bottom-color: var(--a);
}
.waiting.dragging {
  opacity: 0.6;
}
.drag {
  cursor: grab;
  padding: 6px 2px;
  gap: 1px;
  color: var(--sub);
  font-size: 12px;
  flex-direction: column;
}
.drag svg {
  pointer-events: none;
}
.waiting .job {
  text-align: left;
  padding: 6px;
  min-width: 0;
}
.waiting small {
  overflow: hidden;
  text-overflow: ellipsis;
}
.move {
  display: grid;
}
.move button {
  padding: 4px;
  color: var(--a);
}
</style>
