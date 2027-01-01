<script lang="ts">
type Draft = { text: string; original: string; revision: number }
const drafts = new Map<string, Draft>()
export function forgetNotes(ids: Set<string>) {
  for (const id of ids) drafts.delete(id)
}
</script>
<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { NotebookPen, Star, Trash2 } from '@lucide/vue'
import { api, notify, online, snapshot } from '../client'
import { inspecting, parameterMode } from '../flow/editor'
import { display } from '../flow/labels'
import { loadingGraph } from './history'
import { type Annotation, type Run, stageText, finished } from './protocol'
import { historyDeletion } from './historyDeletion'
import { refresh } from './monitor'
import { lost, runs, tab, target } from './state'
import OutputFolder from './OutputFolder.vue'

const props = defineProps<{ run: Run; mismatch: string }>()
defineEmits<{ inspect: []; remove: [id: string] }>()
const canMark = computed(() => snapshot.value.capabilities.features.includes('run_annotations'))
const current = computed(() => props.run.annotation ?? { starred: false, note: '', revision: 0 })
const saved = () => ({
  text: current.value.note,
  original: current.value.note,
  revision: current.value.revision,
})
const draft = ref(drafts.get(props.run.id) ?? saved())
const opened = ref(drafts.has(props.run.id))
const busy = ref(false)
const dirty = computed(() => draft.value.text !== draft.value.original)
const conflict = computed(
  () =>
    dirty.value &&
    draft.value.revision < current.value.revision &&
    current.value.note !== draft.value.original,
)
watch(
  () => draft.value.text,
  () => {
    if (dirty.value) drafts.set(props.run.id, { ...draft.value })
    else drafts.delete(props.run.id)
  },
  { flush: 'sync' },
)
watch(current, () => {
  if (!dirty.value) draft.value = saved()
})
function discard() {
  drafts.delete(props.run.id)
  draft.value = saved()
  opened.value = false
}
function publish(id: string, annotation?: Annotation) {
  if (!annotation) return
  const update = (r: Run) =>
    r.id === id && (r.annotation?.revision ?? 0) < annotation.revision ? { ...r, annotation } : r
  if (target.value) target.value = update(target.value)
  runs.value = runs.value.map(update)
}
async function save(star = false) {
  const id = props.run.id
  if (busy.value || !online.value || lost.value || (!star && (conflict.value || !dirty.value))) return
  busy.value = true
  try {
    const annotation = await api<Annotation>(
      '/runs/' + id + '/annotation',
      {
        revision: current.value.revision,
        ...(star ? { starred: !current.value.starred } : { note: draft.value.text }),
      },
      true,
      AbortSignal.timeout(10000),
    )
    publish(id, annotation)
    if (!star) {
      drafts.delete(id)
      opened.value = false
      draft.value = { text: annotation.note, original: annotation.note, revision: annotation.revision }
    }
  } catch (e) {
    notify(e)
    try {
      const row = await api<Run>('/runs/' + id, undefined, true, AbortSignal.timeout(8000))
      publish(id, row.annotation)
    } catch {
      void refresh()
    }
  } finally {
    busy.value = false
  }
}
function keepDraft() {
  draft.value = { ...saved(), text: draft.value.text }
  if (dirty.value) drafts.set(props.run.id, { ...draft.value })
  else drafts.delete(props.run.id)
}
</script>
<template>
  <div class="run-meta">
    <b :title="run.name + ' · ' + run.id">{{ run.name }}</b>
    <div class="metadata">
      <template v-if="canMark">
        <button
          :title="tx('收藏任务')"
          :aria-label="tx('收藏任务')"
          :aria-pressed="current.starred"
          :disabled="busy || !online || lost"
          @click="save(true)"
        >
          <Star :size="15" :fill="current.starred ? 'currentColor' : 'none'" />
        </button>
        <button
          :title="current.note || tx('编辑训练备注')"
          :aria-label="tx('训练备注')"
          :aria-expanded="opened"
          @click="opened = !opened"
        >
          <NotebookPen :size="15" />
          {{ dirty ? tx('备注 · 未保存') : tx('备注') }}
        </button>
      </template>
      <OutputFolder v-if="tab !== '产物'" :run="run" compact />
      <button
        v-if="historyDeletion && finished(run.status)"
        class="remove-record"
        :title="tx('删除历史记录，保留本地文件')"
        :aria-label="tx('删除历史记录')"
        :disabled="busy || !online || lost || loadingGraph"
        @click="$emit('remove', run.id)"
      >
        <Trash2 :size="15" />
      </button>
    </div>
    <small class="model-label">
      {{ display(run.base_model) }} · {{ display(run.adapter) }} · {{ display(run.device) }}
    </small>
    <small v-if="mismatch" class="warning">{{ mismatch }}</small>
    <button
      v-if="snapshot.capabilities.features.includes('history') && inspecting !== run.id"
      class="inspect-run"
      :disabled="loadingGraph || !online"
      :title="tx('查看提交时的只读画布，保留当前草稿和监视器')"
      @click="$emit('inspect')"
    >
      {{ loadingGraph ? tx('正在读取…') : parameterMode ? tx('查看运行参数') : tx('查看运行画布') }}
    </button>
    <small v-else-if="inspecting === run.id">{{ tx('当前运行快照') }}</small>
    <div class="grow" />
    <span :class="run.status" :title="stageText(run)" role="status">{{ stageText(run) }}</span>
  </div>
  <div v-if="opened && canMark" class="annotation-editor">
    <div v-if="conflict" class="conflict">
      {{ tx('此备注已在其他窗口修改。已保存的内容为「{0}」。', current.note || tx('空')) }}
      <button @click="keepDraft">{{ tx('继续编辑我的内容') }}</button>
    </div>
    <textarea
      v-model="draft.text"
      :aria-label="tx('训练备注内容')"
      rows="2"
      maxlength="2000"
      :disabled="busy"
      :placeholder="tx('记录本次训练的改动和观察，Ctrl + Enter 保存')"
      @keydown.ctrl.enter.prevent="save()"
    />
    <button class="outline" :disabled="busy" @click="discard">
      {{ dirty ? tx('放弃修改') : tx('收起') }}
    </button>
    <button class="primary" :disabled="!dirty || conflict || busy || !online || lost" @click="save()">
      {{ tx('保存备注') }}
    </button>
  </div>
</template>
<style scoped>
.metadata {
  display: flex;
  align-items: center;
  gap: 2px;
  flex: none;
}
.metadata button {
  font-size: 12px;
  padding: 4px;
  color: var(--a);
  gap: 4px;
}
.metadata button[aria-pressed='true'],
.metadata button[aria-expanded='true'] {
  background: var(--active);
}
.annotation-editor {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 8px;
  flex-wrap: wrap;
  max-height: 50%;
  overflow: auto;
  flex: none;
}
.annotation-editor textarea {
  flex: 1;
  min-width: min(190px, 100%);
  font-size: 13px;
  resize: vertical;
}
.conflict {
  flex-basis: 100%;
  color: var(--warn);
  overflow-wrap: anywhere;
}
.metadata .remove-record:hover:enabled {
  color: var(--error);
  background: color-mix(in srgb, var(--error) 9%, transparent);
}
.run-meta b {
  min-width: 54px;
}
.model-label {
  overflow: hidden;
  text-overflow: ellipsis;
}
@container (max-width:740px) {
  .model-label {
    display: none;
  }
  .run-meta {
    gap: 4px !important;
    overflow-x: auto;
  }
}
</style>
