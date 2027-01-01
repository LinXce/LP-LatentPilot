<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import { ArrowLeft, ArrowRight, Check, ChevronDown, Cpu, RotateCw, WandSparkles } from '@lucide/vue'
import { api, notify, online, snapshot } from '../client'
import { errorMessage } from '../format'
import { activePage, doc, edit, readonly } from '../flow/editor'
import { finishDraftInput } from '../flow/draftInput'
import { exchange } from '../flow/documents'
import { previewReuse } from '../flow/trainingReuse'
import { branchHosts } from '../flow/reuseSettings'
import { chooseSettings, type ChoiceContext, type ChoicePlan } from '../flow/trainingChoices'
import type { Snapshot as RunSnapshot } from '../run/protocol'
import ModeButtons from './ModeButtons.vue'
import Modal from './Modal.vue'

const emit = defineEmits<{ back: []; close: [] }>()
const plan = shallowRef<ChoicePlan>()
const facts = shallowRef<ChoiceContext>()
const error = ref('')
const pending = ref(false)
const stale = ref(false)
const prior = ref(false)
const picked = ref(new Set<string>())
let current: AbortController | undefined
const sources = [
  { key: 'base', label: '按底模' },
  { key: 'previous', label: '同目录上次训练' },
] as const
function invalidate() {
  current?.abort()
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
  const signal = controller.signal
  if (refresh) facts.value = undefined
  error.value = ''
  stale.value = false
  prior.value = source === 'previous'
  pending.value = true
  plan.value = undefined
  picked.value = new Set()
  try {
    if (readonly.value) throw Error('只能对可编辑工作流选参')
    if (branchHosts(flow).byKind('state').length)
      throw Error('完整续训需保留原配置。更换配置时请用权重初始化新的训练任务。')
    if (!facts.value && online.value) {
      const result = await api<ChoiceContext>(
        '/training/choices',
        { flow: exchange(flow, catalog.capabilities.engine_version), target: flow.target },
        true,
        signal,
      )
      if (signal.aborted) return
      facts.value = result
    }
    let record: RunSnapshot | undefined
    if (source === 'previous') {
      const id = facts.value?.previous?.id
      if (!id) throw Error('没有相同底模和数据目录的可用训练记录')
      record = await api<RunSnapshot>(
        '/runs/' + encodeURIComponent(id) + '/snapshot',
        undefined,
        true,
        signal,
      )
    }
    if (signal.aborted) return
    const choices = chooseSettings(flow, catalog, facts.value, record)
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
function apply() {
  const ready = preview.value?.result
  finishDraftInput()
  const selected = plan.value?.plan
  if (
    !ready ||
    !selected ||
    preview.value?.result !== ready ||
    doc.value !== selected.original ||
    snapshot.value !== selected.catalog ||
    activePage.value.saving ||
    readonly.value ||
    stale.value
  )
    return
  const count = ready.changes.length
  if (edit({ nodes: ready.next.nodes, edges: ready.next.edges })) {
    notify('已应用 ' + count + ' 项参数，可一次撤销。预检时再核对生效值。')
    emit('back')
  }
}
</script>

<template>
  <Modal title="自动选参" class="training-choices" @close="emit('close')">
    <div class="choice-tool">
      <strong :title="doc.name">{{ doc.name }}</strong>
      <ModeButtons
        v-if="facts?.previous"
        title="选参依据"
        :choices="sources"
        :active="prior ? 'previous' : 'base'"
        @choose="load($event)"
      />
      <button
        class="outline refresh"
        aria-label="重新选参"
        title="重新读取本机条件"
        :disabled="pending"
        @click="load('base', true)"
      >
        <RotateCw :size="15" />
      </button>
    </div>
    <p v-if="stale" class="setup-warning" role="alert">工作流或引擎已变化，请重新选参。</p>
    <p v-else-if="pending" class="pending" role="status">
      {{ prior ? '正在读取历史参数…' : '正在核对本机显卡、底模文件头和训练记录…' }}
    </p>
    <p v-else-if="error" class="setup-warning" role="alert">{{ error }}</p>
    <template v-else-if="plan">
      <div class="basis">
        <div>
          <WandSparkles :size="16" />
          <strong :title="plan.title">{{ plan.title }}</strong>
        </div>
        <div v-if="formats || facts?.machine">
          <Cpu :size="14" />
          <span>
            {{ [formats, facts?.machine?.name, budget && '上限 ' + budget].filter(Boolean).join(' · ') }}
          </span>
        </div>
        <p v-if="prior">
          同底模、算法、设备类型、数据目录和分辨率。目录内容可能已变化。加速选项按当前设备重新计算。
        </p>
        <p v-if="!facts">离线模式仅使用内置方案。连接引擎后可以核对本地精度和历史记录。</p>
        <p v-else-if="!Object.keys(facts.values).length">{{ facts.reasons.join(' ') }}</p>
      </div>
      <p v-if="plan.choices.some((o) => !o.reason)" class="explain">
        只预选不覆盖已有值的建议。批次和训练时长需手动勾选。保留数据、输出和采样设置。
      </p>
      <p v-else-if="plan.unchanged.length" class="matches">
        <Check :size="16" />
        当前参数与可用建议一致。
      </p>
      <div v-for="item in plan.choices" :key="item.id" class="choice-item" :class="{ locked: item.reason }">
        <label v-if="!item.reason">
          <input v-model="picked" :aria-label="item.title" type="checkbox" :value="item.id" />
          <strong>{{ item.title }}</strong>
          <span v-if="plan.explicit.has(item.id)" class="preset">已填写</span>
          <span v-if="item.add" class="addition">
            补接{{ snapshot.capabilities.nodes[item.add.kind].title }}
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
          已一致 · {{ plan.unchanged.length }} 组
        </summary>
        <div v-for="item in plan.unchanged" :key="item.id">
          <span>{{ item.title }}</span>
          <span>{{ item.note || '与当前设置一致' }}</span>
        </div>
      </details>
    </template>
    <template #footer>
      <button class="outline" @click="emit('back')">
        <ArrowLeft :size="14" />
        返回训练准备
      </button>
      <span class="footer-hint" :class="{ problem: preview?.error }" aria-live="polite">
        {{ preview?.error || (changeCount ? '将修改 ' + changeCount + ' 项，可一次撤销' : '') }}
      </span>
      <button v-if="stale" class="primary" @click="load('base', true)">重新选参</button>
      <button v-else class="primary" :disabled="!changeCount || activePage.saving" @click="apply">
        <Check :size="16" />
        应用所选
      </button>
    </template>
  </Modal>
</template>

<style scoped src="./trainingChoices.css"></style>
