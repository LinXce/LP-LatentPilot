<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onScopeDispose, ref, watch } from 'vue'
import { ChevronLeft, CircleCheck, ListPlus, X } from '@lucide/vue'
import { snapshot, updateRoots } from '../client'
import { doc, draft, readonly } from '../flow/editor'
import { batchBranch, batchName, maxBatchJobs, type DatasetChoice } from '../flow/batch'
import { effective } from '../flow/modules'
import { datasetName } from '../library/datasetNames'
import { resolved } from '../flow/resources'
import { errorMessage } from '../format'
import { canSubmit } from '../run/submission'
import { pendingBatch, submitBatch, checkBatchItem, type BatchPlan } from '../run/batchQueue'
import BatchChoices from '../library/BatchChoices.vue'
import ParamSelect from './ParamSelect.vue'
import Modal from './Modal.vue'

const emit = defineEmits<{ close: []; back: [] }>()
const original = doc.value
const source = draft()
const caps = snapshot.value.capabilities
const { slots, paired, output } = batchBranch(source)
const slot = ref(slots[0]?.id || '')
const picks = ref<DatasetChoice[]>([])
const preview = computed(() => picks.value.map((p, i) => (output ? batchName(output, i, p.title) : '')))
type Result = { state: 'working' | 'failed' | 'ready'; line: string; plan?: BatchPlan }
const rows = ref<Result[]>([])
const issue = ref(''),
  checking = ref(false),
  sending = ref(false),
  expired = ref(false)
const changed = computed(
  () => doc.value !== original || snapshot.value.capabilities !== caps || readonly.value,
)
const complete = computed(
  () =>
    picks.value.length >= 2 &&
    rows.value.length === picks.value.length &&
    rows.value.every((r) => r.state === 'ready' && r.plan),
)
const ready = computed(() => complete.value && !expired.value)
const trouble = computed(() =>
  !output
    ? tx('请先连接一个权重输出节点。')
    : !slots.length
      ? paired
        ? tx('批量训练需要正负配对图片，请切换 Slider 的训练方式。')
        : tx('请先接入一个用于训练的普通数据集节点。')
      : '',
)
let controller: AbortController | undefined, timer: number | undefined
function stop() {
  controller?.abort()
  controller = undefined
  checking.value = false
  clearTimeout(timer)
}
function clear() {
  stop()
  rows.value = []
  issue.value = ''
  expired.value = false
}
onScopeDispose(stop)
watch(changed, () => clear())
watch(slot, () => clear())
function choose(pick: DatasetChoice) {
  if (checking.value || sending.value) return
  const i = picks.value.findIndex((p) => p.id === pick.id && p.index === pick.index)
  if (i >= 0) picks.value.splice(i, 1)
  else if (picks.value.length < maxBatchJobs) picks.value.push(pick)
  clear()
}
const slotTitle = (i: number) => {
  const n = slots[i]
  const ref = effective(source, n)['data.directory']
  return (
    ((ref && datasetName(String(ref), n.dataset_id)) ||
      n.label ||
      (paired ? tx('配对图片') : tx('数据集 {0}', i + 1))) + (ref ? ' · ' + resolved(String(ref)) : '')
  )
}
function markExpiry() {
  const until = Math.min(...rows.value.map((r) => r.plan!.expires)) * 1000 - Date.now()
  if (until <= 0) expired.value = true
  else
    timer = window.setTimeout(() => {
      expired.value = true
    }, until)
}
async function inspect() {
  if (
    checking.value ||
    sending.value ||
    changed.value ||
    !canSubmit.value ||
    pendingBatch.value ||
    picks.value.length < 2
  )
    return
  clear()
  checking.value = true
  const ctrl = (controller = new AbortController())
  try {
    await updateRoots()
    for (const [i, pick] of picks.value.entries()) {
      if (ctrl.signal.aborted) return
      rows.value[i] = { state: 'working', line: tx('预检中…') }
      try {
        const plan = await checkBatchItem(source, slot.value, pick, i, ctrl.signal, (line) => {
          if (!ctrl.signal.aborted) rows.value[i].line = line
        })
        if (ctrl.signal.aborted) return
        rows.value[i] = { state: 'ready', line: tx('{0} 个样本 · {1} 步', plan.examples, plan.steps), plan }
      } catch (e) {
        if (ctrl.signal.aborted) return
        rows.value[i] = { state: 'failed', line: errorMessage(e) }
      }
    }
    if (complete.value) markExpiry()
    else issue.value = tx('部分任务未通过预检，整批尚未入队。请修正或移除失败项后重新预检。')
  } catch (e) {
    if (!ctrl.signal.aborted) issue.value = errorMessage(e)
  } finally {
    if (!ctrl.signal.aborted) checking.value = false
  }
}
async function send() {
  if (checking.value || sending.value || !canSubmit.value) return
  if (!pendingBatch.value && (!ready.value || changed.value)) return
  issue.value = ''
  sending.value = true
  try {
    await submitBatch(pendingBatch.value ? undefined : rows.value.map((r) => r.plan!))
    emit('close')
  } catch (e) {
    issue.value = errorMessage(e)
    if (!pendingBatch.value) rows.value = []
  } finally {
    sending.value = false
  }
}
</script>

<template>
  <Modal :title="tx('批量训练')" class="batch-training" :close-locked="sending" @close="emit('close')">
    <div v-if="pendingBatch" class="summary-strip batch-notice" role="status">
      {{
        sending
          ? tx('正在确认 {0} 项训练…', pendingBatch.checks.length)
          : tx(
              '上次提交的 {0} 项任务尚未收到确认。请用原编号重试，已经入队的任务会返回原编号。',
              pendingBatch.checks.length,
            )
      }}
    </div>
    <p v-else-if="trouble || changed" role="alert">
      {{ changed ? tx('工作流或引擎已更改，请返回重新选择。') : trouble }}
    </p>
    <template v-else>
      <div class="batch-target summary-strip">
        <strong>{{ source.name }}</strong>
        <label v-if="slots.length > 1">
          {{ tx('替换节点') }}
          <ParamSelect
            :value="slot"
            :disabled="checking"
            @change="slot = ($event.target as HTMLSelectElement).value"
          >
            <option v-for="(n, i) in slots" :key="n.id" :value="n.id">{{ slotTitle(i) }}</option>
          </ParamSelect>
        </label>
        <span v-else>{{ slotTitle(0) }}</span>
      </div>
      <p>
        {{
          tx(
            '每个{0}单独训练一次。只在任务副本中替换所选节点的资源和输出名称，保留训练参数与其他数据集。需要本地模型齐全。',
            paired ? tx('配对组') : tx('数据集'),
          )
        }}
      </p>
      <div class="batch-grid">
        <BatchChoices :inert="checking" :paired="paired" :picks="picks" @choose="choose" />
        <section :aria-label="tx('独立训练任务')">
          <div class="batch-title">
            <strong>{{ tx('独立训练任务') }}</strong>
            <span>{{ picks.length }} / {{ maxBatchJobs }}</span>
          </div>
          <ol v-if="picks.length" aria-live="polite">
            <li v-for="(pick, i) in picks" :key="pick.id + ':' + pick.index">
              <div>
                <strong>{{ pick.title }}</strong>
                <small :title="rows[i]?.plan?.path">{{ tx('输出 · {0}', preview[i]) }}</small>
                <span v-if="rows[i]" :class="rows[i].state">
                  <CircleCheck v-if="rows[i].state === 'ready'" :size="13" />
                  {{ rows[i].line }}
                </span>
              </div>
              <button :disabled="checking" :aria-label="tx('移除 {0}', pick.title)" @click="choose(pick)">
                <X :size="15" />
              </button>
            </li>
          </ol>
          <p v-else class="batch-empty">
            {{ tx('从资源库选 2 到 {0} 项，按选择顺序加入队列。', maxBatchJobs) }}
          </p>
        </section>
      </div>
    </template>
    <p v-if="issue" class="error" role="alert">{{ issue }}</p>
    <p v-else-if="expired" role="alert">{{ tx('预检已过期，请重新预检。') }}</p>
    <template #footer>
      <button class="outline" :disabled="sending" @click="emit('back')">
        <ChevronLeft :size="15" />
        {{ tx('返回准备') }}
      </button>
      <div class="grow" />
      <template v-if="!trouble || pendingBatch">
        <button v-if="pendingBatch" class="primary" :disabled="sending || !canSubmit" @click="send">
          {{ tx('用原编号重试') }}
        </button>
        <button v-else-if="checking" class="outline" @click="clear">{{ tx('停止后续预检') }}</button>
        <button
          v-else-if="ready"
          class="primary"
          :disabled="changed || sending || !canSubmit"
          @click="send"
        >
          <ListPlus :size="16" />
          {{ tx('全部入队 · {0} 项', picks.length) }}
        </button>
        <button
          v-else
          class="primary"
          :disabled="picks.length < 2 || changed || sending || !canSubmit"
          @click="inspect"
        >
          <CircleCheck :size="16" />
          {{ tx('逐项预检') }}
        </button>
      </template>
    </template>
  </Modal>
</template>
<style scoped>
.modal.batch-training {
  width: min(94vw, 890px);
  font-size: 13px;
}
.batch-target,
.batch-title,
.batch-grid li,
.batch-target label {
  display: flex;
  gap: 9px;
  align-items: center;
  justify-content: space-between;
}
.batch-target,
.batch-notice {
  padding: 12px 14px;
  flex-wrap: wrap;
  overflow-wrap: anywhere;
}
.batch-target label {
  min-width: 0;
  max-width: 100%;
  white-space: nowrap;
}
.batch-target select {
  max-width: 360px;
  min-width: 0;
}
p {
  line-height: 1.6;
}
p:not(.error),
.batch-target span,
small,
.batch-title span {
  color: var(--muted);
}
.batch-grid {
  display: grid;
  grid-template-columns: minmax(0, 4fr) minmax(0, 5fr);
  gap: 18px;
}
.batch-title {
  min-height: 34px;
}
ol,
.batch-empty {
  max-height: min(42vh, 400px);
  overflow: auto;
  padding: 0;
  margin: 9px 0;
  border: 1px solid var(--line);
}
.batch-grid li {
  padding: 10px 12px;
  overflow-wrap: anywhere;
  background: var(--panel);
  border-bottom: 1px solid var(--line);
  line-height: 1.6;
}
.batch-grid li:last-child {
  border-bottom: 0;
}
.batch-grid li button {
  flex: none;
  padding: 5px;
}
small,
li span {
  display: block;
  font-size: 12px;
}
.failed {
  color: var(--error);
}
.ready,
.working {
  color: var(--a);
}
.ready svg {
  vertical-align: -2px;
  margin-right: 5px;
}
.batch-empty {
  padding: 24px 12px;
  border-style: dashed;
  text-align: center;
}
@media (max-width: 680px) {
  .batch-grid {
    grid-template-columns: minmax(0, 1fr);
    gap: 10px;
  }
}
</style>
