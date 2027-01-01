<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, useId } from 'vue'
import { AlertTriangle, FolderCheck, Star, Trash2 } from '@lucide/vue'
import Modal from '../ui/Modal.vue'
import { online, notify } from '../client'
import { pinSession, type PinnedRequest } from '../http'
import { errorMessage } from '../format'
import { reviewDeletion, type HistoryRemoval, type RemovalPreview } from './historyDeletion'
import { actionPending, lost } from './state'
import { statuses } from './protocol'
import { refresh } from './monitor'

const props = defineProps<{ request: HistoryRemoval }>()
const emit = defineEmits<{ close: []; removed: [ids: string[], revision: number] }>()
const summaryId = useId()
const preview = shallowRef<RemovalPreview>()
const issue = ref('')
const sending = ref(false)
const controller = new AbortController()
let pinned: PinnedRequest | undefined
const count = computed(() => props.request.ids.length)
const scope = computed(() => {
  const pick = props.request.selection
  if (!('all' in pick)) return count.value === 1 ? tx('当前记录') : tx('手动选择')
  return (
    (pick.starred ? tx('收藏') : tx('历史')) +
    (pick.search ? tx(' · 搜索「{0}」', pick.search) : '') +
    (pick.exclude.length ? tx(' · 已排除 {0} 条', pick.exclude.length) : tx(' · 跨页全选'))
  )
})
const locked = computed(
  () => sending.value || !preview.value || actionPending.value || !online.value || lost.value,
)
onMounted(async () => {
  try {
    pinned = await pinSession()
    if (controller.signal.aborted) return
    const plan = await reviewDeletion(props.request.selection, controller.signal, pinned)
    if (controller.signal.aborted) return
    const expected = new Set(props.request.ids)
    if (plan.ids.length !== expected.size || plan.ids.some((id) => !expected.has(id)))
      throw Error(tx('筛选结果已变化，请重新选择要删除的记录。'))
    preview.value = plan
  } catch (e) {
    if (!controller.signal.aborted) issue.value = errorMessage(e)
  }
})
onBeforeUnmount(() => controller.abort())
async function remove() {
  if (locked.value || !preview.value || !pinned) return
  const plan = preview.value
  sending.value = actionPending.value = true
  try {
    const result = await pinned<{ deleted: number; revision: number }>(
      '/runs/history/delete',
      { selection: props.request.selection, confirm: plan.digest },
      AbortSignal.timeout(60000),
    )
    if (result.deleted !== count.value || !Number.isSafeInteger(result.revision))
      throw Error(tx('没有收到完整回执。请刷新历史记录，核实后再操作。'))
    emit('removed', plan.ids, result.revision)
    notify(tx('已删除 {0} 条历史记录，磁盘文件已保留。', result.deleted))
  } catch (e) {
    // A disconnect may happen after commit. Never repeat a destructive POST.
    preview.value = undefined
    issue.value = tx('{0} 请核对最新列表。', errorMessage(e))
    void refresh(true)
  } finally {
    sending.value = actionPending.value = false
  }
}
</script>
<template>
  <Modal :title="tx('删除历史记录')" class="delete-history" :close-locked="sending" @close="emit('close')">
    <p v-if="issue" class="error" role="alert">{{ issue }}</p>
    <p v-else-if="!preview" role="status">{{ tx('正在核对所选记录…') }}</p>
    <template v-else>
      <div class="question">
        <AlertTriangle :size="20" aria-hidden="true" />
        <div>
          <strong>{{ tx('确认删除 {0} 条已结束的训练记录？', count) }}</strong>
          <small>{{ scope }}</small>
        </div>
      </div>
      <div class="examples">
        <div v-for="run in preview.examples" :key="run.id" class="example">
          <b :title="run.name">{{ run.name }}</b>
          <small>{{ statuses[run.status] }}</small>
          <code>{{ run.id.slice(0, 7) }}</code>
        </div>
        <small v-if="count > preview.examples.length">
          {{ tx('另有 {0} 条', count - preview.examples.length) }}
        </small>
      </div>
      <p v-if="preview.starred" class="starred">
        <Star :size="14" fill="currentColor" />
        {{ tx('包含 {0} 条收藏记录', preview.starred) }}
      </p>
      <p :id="summaryId">
        {{ tx('将删除记录及其快照、日志、曲线和备注，无法撤销。正在执行和排队的任务不受影响。') }}
      </p>
      <div class="kept">
        <FolderCheck :size="17" aria-hidden="true" />
        <span>
          {{ tx('保留输出目录、权重、检查点、样图和已保存的工作流。已有续训节点仍会核对原文件。') }}
        </span>
      </div>
    </template>
    <template #footer>
      <button class="outline" type="button" :disabled="sending" autofocus @click="emit('close')">
        {{ issue ? tx('返回列表') : tx('取消') }}
      </button>
      <button
        v-if="preview"
        class="danger confirm-deletion"
        type="button"
        :disabled="locked"
        :aria-describedby="summaryId"
        @click="remove"
      >
        <Trash2 :size="15" />
        {{ sending ? tx('正在删除…') : tx('删除 {0} 条记录', count) }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.delete-history {
  width: min(94vw, 470px);
}
.question,
.kept,
.example,
.starred {
  display: flex;
  align-items: center;
  gap: 9px;
}
.question {
  align-items: flex-start;
  color: var(--error);
}
.question strong {
  font-size: 15px;
  color: var(--fg);
}
.question small {
  display: block;
  overflow-wrap: anywhere;
  color: var(--sub);
  margin-top: 4px;
}
.question svg,
.kept svg,
.starred svg {
  flex: none;
}
.examples {
  margin-top: 14px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 5px 10px;
  font-size: 13px;
}
.example {
  padding: 6px 0;
}
.example + .example {
  border-top: 1px solid var(--line);
}
.example b {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-right: auto;
}
.examples small,
.example code {
  color: var(--sub);
  font-size: 12px;
  flex: none;
}
.example code {
  font-family: var(--mono);
}
.starred {
  color: var(--warn);
  font-weight: 600;
}
.kept {
  align-items: flex-start;
  color: var(--a);
  padding: 10px 12px;
  background: var(--tint-bg);
  border-radius: var(--radius);
}
.kept svg {
  margin-top: 2px;
}
.delete-history p,
.kept {
  font-size: 13px;
  line-height: 1.65;
}
.delete-history .confirm-deletion {
  border-color: var(--error);
  padding: 8px 14px;
  gap: 6px;
}
</style>
