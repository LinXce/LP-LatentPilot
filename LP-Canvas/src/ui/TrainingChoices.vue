<script setup lang="ts">
import { engineMessage } from '../i18n/engine.ts'
import { dateFormatter, tx } from '../i18n/core.ts'
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import { ArrowLeft, ArrowRight, Check, ChevronDown, Cpu, RotateCw, WandSparkles } from '@lucide/vue'
import { api, ApiError, notify, online, snapshot } from '../client'
import { errorMessage } from '../format'
import { display } from '../flow/labels'
import { activePage, doc, edit, readonly } from '../flow/editor'
import { finishDraftInput } from '../flow/draftInput'
import { exchange } from '../flow/documents'
import { previewReuse } from '../flow/trainingReuse'
import { branchHosts } from '../flow/reuseSettings'
import {
  chooseSettings,
  type ChoiceContext,
  type ChoicePlan,
  type TrainingPrecedent,
} from '../flow/trainingChoices'
import type { Snapshot as RunSnapshot } from '../run/protocol'
import ModeButtons from './ModeButtons.vue'
import Modal from './Modal.vue'
import ParamSelect from './ParamSelect.vue'

const emit = defineEmits<{ back: []; close: [] }>()
const plan = shallowRef<ChoicePlan>()
const facts = shallowRef<ChoiceContext>()
const error = ref('')
const pending = ref(false)
const checkingSource = ref(false)
const stale = ref(false)
const prior = ref(false)
const picked = ref(new Set<string>())
let current: AbortController | undefined
const historyId = ref('')
const history = computed(() => {
  const rows = facts.value?.matches
  return rows?.length ? [...rows].sort((a, b) => Number(!!b.starred) - Number(!!a.starred)) : []
})
const selected = computed(
  () =>
    history.value.find((item) => item.id === historyId.value) ??
    (facts.value?.previous?.id === historyId.value ? facts.value.previous : undefined),
)
const sources = computed(
  () =>
    [
      { key: 'base', label: tx('按底模') },
      { key: 'previous', label: history.value.length > 1 ? tx('同目录历史') : tx('同目录上次训练') },
    ] as const,
)
const timestamp = dateFormatter({
  dateStyle: 'short',
  timeStyle: 'medium',
  hour12: false,
})
function historyLabel(item: TrainingPrecedent) {
  return (
    (item.starred ? '★ ' : '') +
    [
      item.created && timestamp.format(item.created * 1000),
      display(item.optimizer),
      item.rank && 'R' + item.rank,
      item.name,
    ]
      .filter(Boolean)
      .join(' · ')
  )
}
function chooseHistory(event: Event) {
  historyId.value = (event.target as HTMLSelectElement).value
  void load('previous')
}
function invalidate() {
  current?.abort()
  checkingSource.value = false
  current = undefined
  stale.value = true
  pending.value = false
  plan.value = undefined
  facts.value = undefined
  picked.value = new Set()
}
watch([doc, snapshot, activePage, readonly], invalidate, { flush: 'sync' })
onBeforeUnmount(() => current?.abort())

async function load(source: 'base' | 'previous' = 'base', refresh = false) {
  const flow = doc.value,
    catalog = snapshot.value
  current?.abort()
  const controller = new AbortController()
  current = controller
  checkingSource.value = false
  const signal = controller.signal
  if (refresh) facts.value = undefined
  error.value = ''
  stale.value = false
  prior.value = source === 'previous'
  pending.value = true
  plan.value = undefined
  picked.value = new Set()
  try {
    if (readonly.value) throw Error(tx('只能对可编辑工作流选参'))
    if (branchHosts(flow).byKind('state').length)
      throw Error(tx('完整续训需保留原配置。更换配置时请用权重初始化新的训练任务。'))
    if (!facts.value && online.value) {
      const result = await api<ChoiceContext>(
        '/training/choices',
        { flow: exchange(flow, catalog.capabilities.engine_version), target: flow.target },
        true,
        signal,
      )
      if (signal.aborted) return
      facts.value = result
      historyId.value = result.previous?.id ?? ''
    }
    let record: RunSnapshot | undefined
    let context = facts.value
    if (source === 'previous') {
      const item = selected.value
      if (!item || !context) throw Error(tx('没有相同底模和数据目录的可用训练记录'))
      context = { ...context, previous: item }
      record = await api<RunSnapshot>(
        '/runs/' + encodeURIComponent(item.id) + '/snapshot',
        undefined,
        true,
        signal,
      )
    }
    if (signal.aborted) return
    const choices = chooseSettings(flow, catalog, context, record)
    plan.value = choices
    picked.value = new Set(choices.picked)
  } catch (cause) {
    if (!signal.aborted) error.value = errorMessage(cause)
  } finally {
    if (current === controller) pending.value = false
  }
}
void load()
const formats = computed(() => Object.keys(facts.value?.formats ?? {}).join(' + '))
const budget = computed(() =>
  facts.value?.budget_mib ? (facts.value.budget_mib / 1024).toFixed(1) + ' GiB' : undefined,
)
const preview = computed(() => {
  if (!plan.value || !picked.value.size || pending.value || stale.value || readonly.value) return
  try {
    return { result: previewReuse(plan.value.plan, picked.value) }
  } catch (e) {
    return { error: errorMessage(e) }
  }
})
const changeCount = computed(() => preview.value?.result?.changes.length ?? 0)
async function apply() {
  const ready = preview.value?.result
  finishDraftInput()
  const target = plan.value?.plan
  const origin = prior.value && selected.value
  const controller = current
  if (!ready || !target || !controller || checkingSource.value || preview.value?.result !== ready) return
  if (origin && origin.snapshot_digest) {
    checkingSource.value = true
    try {
      const result = await api<{ snapshot_digest: string }>(
        '/runs/' + encodeURIComponent(origin.id) + '/snapshot?digest_only=true',
        undefined,
        false,
        AbortSignal.any([controller.signal, AbortSignal.timeout(6000)]),
      )
      if (result.snapshot_digest !== origin.snapshot_digest) throw Error(tx('历史配置已变化。'))
    } catch (e) {
      if (!controller.signal.aborted) {
        plan.value = undefined
        error.value =
          e instanceof ApiError && e.status === 404
            ? tx('这条历史记录已删除，未修改工作流。请重新选参或选择其他记录。')
            : tx('{0} 未修改工作流，请重新选参。', errorMessage(e))
      }
      return
    } finally {
      if (current === controller) checkingSource.value = false
    }
  }
  if (
    controller.signal.aborted ||
    current !== controller ||
    plan.value?.plan !== target ||
    preview.value?.result !== ready ||
    doc.value !== target.original ||
    snapshot.value !== target.catalog ||
    activePage.value.saving ||
    readonly.value ||
    stale.value
  )
    return
  const count = ready.changes.length
  if (edit({ nodes: ready.next.nodes, edges: ready.next.edges })) {
    notify(tx('已应用 {0} 项参数，可一次撤销。预检时再核对生效值。', count))
    emit('back')
  }
}
</script>

<template>
  <Modal :title="tx('自动选参')" class="training-choices" @close="emit('close')">
    <div class="choice-tool">
      <strong :title="doc.name">{{ doc.name }}</strong>
      <ModeButtons
        v-if="facts?.previous"
        :title="tx('选参依据')"
        :choices="sources"
        :active="prior ? 'previous' : 'base'"
        @choose="load($event)"
      />
      <button
        class="outline refresh"
        :aria-label="tx('重新选参')"
        :title="tx('重新读取本机条件')"
        :disabled="pending"
        @click="load('base', true)"
      >
        <RotateCw :size="15" />
      </button>
    </div>
    <ParamSelect
      v-if="prior && history.length > 1"
      class="history-source"
      :value="historyId"
      :aria-label="tx('选择历史配置')"
      @change="chooseHistory"
    >
      <option v-for="item in history" :key="item.id" :value="item.id">{{ historyLabel(item) }}</option>
    </ParamSelect>
    <p v-if="stale" class="setup-warning" role="alert">{{ tx('工作流或引擎已变化，请重新选参。') }}</p>
    <p v-else-if="pending" class="pending" role="status">
      {{ prior ? tx('正在读取历史参数…') : tx('正在核对本机显卡、底模文件头和训练记录…') }}
    </p>
    <p v-else-if="error" class="setup-warning" role="alert">{{ error }}</p>
    <template v-else-if="plan">
      <div class="basis">
        <div>
          <WandSparkles :size="16" />
          <strong :title="plan.title">{{ prior && selected?.created ? selected.name : plan.title }}</strong>
        </div>
        <div v-if="formats || facts?.machine">
          <Cpu :size="14" />
          <span>
            {{
              [formats, facts?.machine?.name, budget && tx('上限 {0}', budget)].filter(Boolean).join(' · ')
            }}
          </span>
        </div>
        <p v-if="prior && selected?.created" class="reference">
          <span>{{ tx('{0} 步', selected.steps) }}</span>
          <span>{{ display(selected.optimizer) }}</span>
          <span v-if="selected.lr != null">{{ tx('学习率 {0}', selected.lr) }}</span>
          <span v-if="selected.rank != null">Rank {{ selected.rank }}</span>
          <span v-if="selected.alpha != null">Alpha {{ selected.alpha }}</span>
          <span :title="selected.id">#{{ selected.id.slice(0, 8) }}</span>
        </p>
        <p v-if="prior">
          {{
            tx('同底模、算法、设备类型、数据范围和分辨率。目录内容可能已变化。加速选项按当前设备重新计算。')
          }}
        </p>
        <p v-if="!facts">{{ tx('离线模式仅使用内置方案。连接引擎后可以核对本地精度和历史记录。') }}</p>
        <p v-else-if="!Object.keys(facts.values).length">
          {{ facts.reasons.map((reason) => engineMessage(reason)).join(' ') }}
        </p>
      </div>
      <p v-if="plan.choices.some((o) => !o.reason)" class="explain">
        {{ tx('只预选不覆盖已有值的建议。批次和训练时长需手动勾选。保留数据、输出和采样设置。') }}
      </p>
      <p v-else-if="plan.unchanged.length" class="matches">
        <Check :size="16" />
        {{ tx('当前参数与可用建议一致。') }}
      </p>
      <div v-for="item in plan.choices" :key="item.id" class="choice-item" :class="{ locked: item.reason }">
        <label v-if="!item.reason">
          <input v-model="picked" :aria-label="item.title" type="checkbox" :value="item.id" />
          <strong>{{ item.title }}</strong>
          <span v-if="plan.explicit.has(item.id)" class="preset">{{ tx('已填写') }}</span>
          <span v-if="item.add" class="addition">
            {{ tx('补接{0}', tx(snapshot.capabilities.nodes[item.add.kind].title)) }}
          </span>
        </label>
        <p v-else>
          <strong>{{ item.title }}</strong>
          · {{ item.reason }}
        </p>
        <template v-if="!item.reason">
          <p v-if="item.note && !['rank', 'batch', 'duration'].includes(item.id)" class="item-note">
            {{ item.note }}
          </p>
          <div class="diff" v-for="change in item.rows" :key="change.owner + change.key">
            <span>{{ change.title }}</span>
            <span>{{ change.before }}</span>
            <ArrowRight :size="13" aria-hidden="true" />
            <strong>{{ change.after }}</strong>
          </div>
        </template>
      </div>
      <details v-if="plan.unchanged.length" class="kept" :open="!plan.choices.length">
        <summary>
          <ChevronDown :size="14" />
          {{ tx('已一致 · {0} 组', plan.unchanged.length) }}
        </summary>
        <div v-for="item in plan.unchanged" :key="item.id">
          <span>{{ item.title }}</span>
          <span>{{ item.note || tx('与当前设置一致') }}</span>
        </div>
      </details>
    </template>
    <template #footer>
      <button class="outline" @click="emit('back')">
        <ArrowLeft :size="14" />
        {{ tx('返回训练准备') }}
      </button>
      <span class="footer-hint" :class="{ problem: preview?.error }" aria-live="polite">
        {{ preview?.error || (changeCount ? tx('将修改 {0} 项，可一次撤销', changeCount) : '') }}
      </span>
      <button v-if="stale" class="primary" @click="load('base', true)">{{ tx('重新选参') }}</button>
      <button
        v-else
        class="primary"
        :disabled="!changeCount || activePage.saving || checkingSource"
        @click="apply"
      >
        <Check :size="16" />
        {{ checkingSource ? tx('核对来源…') : tx('应用所选') }}
      </button>
    </template>
  </Modal>
</template>

<style scoped src="./trainingChoices.css"></style>
