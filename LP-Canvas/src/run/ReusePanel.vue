<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef } from 'vue'
import { ArrowRight, Check, X, RotateCw } from '@lucide/vue'
import { notify, snapshot } from '../client'
import { errorMessage } from '../format'
import { doc, edit, readonly, activePage } from '../flow/editor'
import { finishDraftInput } from '../flow/draftInput'
import { prepareReuse, previewReuse, type ReusePlan } from '../flow/trainingReuse'
import { node } from '../flow/graph'
import type { Snapshot } from './protocol'
const props = defineProps<{ record: Snapshot; source: string }>()
const emit = defineEmits<{ close: [] }>()
const plan = shallowRef<ReusePlan>()
const error = ref('')
const picked = ref(new Set<string>())
function prepare() {
  finishDraftInput()
  error.value = ''
  picked.value = new Set()
  plan.value = undefined
  if (readonly.value) return
  try {
    plan.value = prepareReuse(doc.value, props.record, snapshot.value)
  } catch (e) {
    error.value = errorMessage(e)
  }
}
prepare()
const stale = computed(
  () => !!plan.value && (doc.value !== plan.value.original || plan.value.catalog !== snapshot.value),
)
const task = computed(() => node(doc.value, doc.value.target))
const preview = computed(() => {
  if (!plan.value || stale.value || !picked.value.size || readonly.value) return
  try {
    return { result: previewReuse(plan.value, picked.value) }
  } catch (e) {
    return { error: errorMessage(e) }
  }
})
const options = computed(() =>
  plan.value?.options.slice().sort((a, b) => Number(!!a.reason) - Number(!!b.reason)),
)
function apply() {
  const current = preview.value?.result
  finishDraftInput()
  if (
    !current ||
    readonly.value ||
    stale.value ||
    !plan.value ||
    preview.value?.result !== current ||
    activePage.value.saving
  )
    return
  if (edit({ nodes: current.next.nodes, edges: current.next.edges })) {
    notify(tx('已复用 {0} 组参数。可一次撤销，训练前请重新预检。', picked.value.size))
    emit('close')
  }
}
</script>
<template>
  <section class="reuse" :aria-label="tx('复用训练参数')">
    <div class="reuse-head">
      <div class="destination">
        <strong>{{ source }}</strong>
        <ArrowRight :size="14" />
        <span>{{ doc.name }} · {{ task?.label || tx('训练任务') }} #{{ doc.target.slice(0, 7) }}</span>
      </div>
      <button :aria-label="tx('收起复用面板')" @click="emit('close')"><X :size="14" /></button>
    </div>
    <p v-if="readonly">{{ tx('当前为只读快照，请返回工作流后再复用。') }}</p>
    <p v-else-if="error || stale || !plan" class="warning">
      {{ error || tx('当前工作流或引擎已变化，请重新预览。') }}
      <button class="outline" @click="prepare">
        <RotateCw :size="13" />
        {{ tx('重新预览') }}
      </button>
    </p>
    <template v-else>
      <div class="reuse-content">
        <div class="options">
          <label v-for="o in options" :key="o.id" :class="{ disabled: o.reason, chosen: picked.has(o.id) }">
            <input
              type="checkbox"
              :aria-label="o.title"
              v-model="picked"
              :disabled="!!o.reason"
              :value="o.id"
            />
            <span>
              {{ o.title }}
              <small v-if="o.reason">{{ o.reason }}</small>
            </span>
            <b v-if="!o.reason">{{ o.changes.length }}</b>
          </label>
        </div>
        <div class="preview">
          <div class="review">
            <strong>{{ picked.size ? tx('确认修改') : tx('勾选左侧参数，预览差异') }}</strong>
            <button class="primary" :disabled="!preview?.result || activePage.saving" @click="apply">
              <Check :size="14" />
              {{ tx('应用到当前工作流') }}
            </button>
          </div>
          <p v-if="!picked.size">
            {{ tx('仅修改当前训练目标的草稿。未勾选的设置、底模和训练起点保持原样，不会启动训练。') }}
          </p>
          <p v-if="preview?.error" class="error" role="alert">{{ preview.error }}</p>
          <template v-if="preview?.result">
            <p v-for="n in preview.result.added" :key="n.id" class="warning">
              {{
                tx(
                  '将补接「{0}」节点{1}',
                  tx(snapshot.capabilities.nodes[n.kind].title),
                  n.kind === 'sample' ? tx('，采样默认关闭') : '',
                )
              }}
            </p>
            <p v-for="o in options?.filter((o) => picked.has(o.id) && o.note)" :key="o.id">{{ o.note }}</p>
            <table :aria-label="tx('复用差异')">
              <thead>
                <tr>
                  <th>{{ tx('参数') }}</th>
                  <th>{{ tx('当前值') }}</th>
                  <th>{{ tx('复用后') }}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="c in preview.result.changes" :key="c.owner + c.key" :data-field="c.key">
                  <td :title="c.key">{{ c.title }}</td>
                  <td>{{ c.before }}</td>
                  <td>{{ c.after }}</td>
                </tr>
              </tbody>
            </table>
            <p>{{ tx('共 {0} 项修改，可用 Ctrl + Z 一次撤销。', preview.result.changes.length) }}</p>
          </template>
        </div>
      </div>
    </template>
  </section>
</template>
<style scoped>
.reuse {
  border: 1px solid var(--accent-line);
  border-radius: var(--radius);
  background: var(--surface);
  margin: 8px 0;
  color: var(--fg);
  font-size: 12px;
  container-type: inline-size;
  overflow-wrap: anywhere;
}
.reuse-head,
.destination,
.review,
.options label {
  display: flex;
  align-items: center;
  gap: 6px;
}
.reuse-head {
  justify-content: space-between;
  background: var(--tint-bg);
  padding: 6px 10px;
  color: var(--a);
}
.destination,
.review {
  flex-wrap: wrap;
}
.reuse-content {
  display: grid;
  grid-template-columns: minmax(172px, 28%) minmax(0, 1fr);
}
.options {
  border-right: 1px solid var(--line);
  padding: 6px;
}
.options label {
  cursor: pointer;
  padding: 6px 7px;
  border-radius: var(--radius-sm);
  line-height: 1.5;
}
.options input {
  flex: none;
  margin: 0;
  accent-color: var(--a);
}
.options .chosen,
.options label:not(.disabled):hover {
  color: var(--a);
  background: var(--active);
}
.options b {
  margin-left: auto;
  color: var(--a);
}
.options small {
  display: block;
  font-size: 11px;
}
.options .disabled {
  color: var(--sub);
  cursor: default;
}
.preview {
  padding: 0 12px 8px;
  min-width: 0;
}
.review {
  justify-content: space-between;
  position: sticky;
  top: 0;
  padding: 8px 0;
  background: var(--surface);
  z-index: 1;
}
.reuse button {
  font-size: 12px;
  padding: 5px 8px;
  gap: 5px;
}
.reuse p {
  margin: 6px 0 10px;
  line-height: 1.55;
}
.reuse > p {
  padding: 4px 10px;
}
.preview p:not(.warning, .error) {
  color: var(--muted);
}
table {
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
  font-variant-numeric: tabular-nums;
}
th,
td {
  text-align: left;
  vertical-align: top;
  padding: 6px 8px;
  border-bottom: 1px solid var(--line);
  white-space: pre-wrap;
}
th {
  background: var(--panel);
}
td:nth-child(2) {
  color: var(--muted);
}
td:last-child {
  color: var(--a);
  background: var(--tint-bg);
}
@container (width < 540px) {
  .reuse-content {
    display: flex;
    flex-direction: column;
  }
  .options {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    border: 0;
    border-bottom: 1px solid var(--line);
  }
}
</style>
