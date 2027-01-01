<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch } from 'vue'
import { Images, RefreshCw, X, ArrowLeftRight } from '@lucide/vue'
import Modal from '../ui/Modal.vue'
import ImageComparison from './ImageComparison.vue'
import { api } from '../http'
import { notify } from '../notifications'
import { target, runs } from './state'
import { type Artifact, type Snapshot } from './protocol'
import { fileUrl, images, data, error, loading, loadAssets, lookup } from './assets'
import FileAvailability from './FileAvailability.vue'
import { folderProblem } from './resultInfo'
import { display } from '../flow/labels'
import { promptTextAt } from '../flow/promptRows'
const left = ref(''),
  right = ref(''),
  other = ref(''),
  open = ref(false),
  side = ref(false)
const comparison = shallowRef<Artifact[]>([])
const unreadable = ref(new Set<string>())
watch(images, () => unreadable.value.clear())
const available = computed(() =>
  unreadable.value.size ? images.value.filter((item) => !unreadable.value.has(item.id)) : images.value,
)
// A search can select a record outside the current unfiltered queue page.
const choices = computed(() => {
  const run = target.value
  return run && !runs.value.some((r) => r.id === run.id) ? [run, ...runs.value] : runs.value
})
const second = computed(() =>
  other.value && target.value?.id !== other.value ? comparison.value : available.value,
)
const selected = computed(() => available.value.find((i) => i.id === left.value))
const alternate = computed(() => second.value.find((i) => i.id === right.value))
const warning = ref('')
function view(item: Artifact) {
  left.value = item.id
  right.value = ''
  other.value = target.value!.id
  open.value = true
}
watch(
  () => target.value?.id,
  () => {
    open.value = false
    other.value = ''
    right.value = ''
  },
)
watch(other, async (k, _, cleanup) => {
  comparison.value = []
  right.value = ''
  if (!k || k === target.value?.id) return
  const request = new AbortController()
  cleanup(() => request.abort())
  try {
    const list = await lookup(k, AbortSignal.any([request.signal, AbortSignal.timeout(15000)]))
    if (!request.signal.aborted && k === other.value) {
      if (folderProblem(list)) notify(folderProblem(list))
      comparison.value = list.samples
      right.value =
        (
          list.samples.find(
            (item) => item.step === selected.value?.step && item.index === selected.value?.index,
          ) ?? list.samples.at(-1)
        )?.id || ''
    }
  } catch (e) {
    if (!request.signal.aborted) notify(e)
  }
})
watch([selected, alternate], async ([a, b], _, cleanup) => {
  warning.value = ''
  if (!a || !b || !target.value) return
  const diff = []
  if (a.step !== b.step) diff.push(tx('步数'))
  if (a.seed !== b.seed) diff.push(tx('采样种子'))
  if (a.width !== b.width || a.height !== b.height) diff.push(tx('尺寸'))
  if (a.ema !== b.ema) diff.push('EMA')
  const stop = new AbortController()
  cleanup(() => stop.abort())
  try {
    const load = (id: string) => api<Snapshot>('/runs/' + id + '/snapshot', undefined, true, stop.signal)
    const first = load(target.value.id)
    const [l, r] = await Promise.all([first, other.value === target.value.id ? first : load(other.value)])
    if (stop.signal.aborted) return
    if (
      l.config.components.base_model !== r.config.components.base_model ||
      (l.model_digest && r.model_digest
        ? l.model_digest !== r.model_digest
        : l.config.model.transformer !== r.config.model.transformer ||
          l.config.model.root !== r.config.model.root)
    )
      diff.push(tx('底模'))
    if ((l.initialization_digest ?? null) !== (r.initialization_digest ?? null)) diff.push(tx('初始化文件'))
    if (l.input_digest !== r.input_digest) diff.push(tx('训练数据'))
    if (l.config.training.seed !== r.config.training.seed) diff.push(tx('训练种子'))
    if (
      (a.prompt ?? promptTextAt(l.config.sample.prompts, a.index)) !==
        (b.prompt ?? promptTextAt(r.config.sample.prompts, b.index)) ||
      l.config.sample.negative_prompt !== r.config.sample.negative_prompt
    )
      diff.push(tx('提示词'))
    if (['shift', 'steps', 'guidance', 'skip_layer'].some((k) => l.config.sample[k] !== r.config.sample[k]))
      diff.push(tx('采样设置'))
    warning.value = diff.length ? tx('对比条件有差异 · {0}', diff.join(tx('、'))) : ''
  } catch {
    if (!stop.signal.aborted) warning.value = tx('无法核对对比条件')
  }
})
function dimensions(a: Artifact) {
  return a.width && a.height ? a.width + ' × ' + a.height : ''
}
function describe(a: Artifact) {
  return tx(
    '步 {0}{1}{2} · 种子 {3}{4}',
    a.step,
    a.manual ? tx(' · 临时采样 {0}', (a.prompt ?? '').slice(0, 80)) : tx(' · 提示 {0}', (a.index ?? 0) + 1),
    dimensions(a) ? ' · ' + dimensions(a) : '',
    a.seed,
    a.ema ? ' · EMA' : '',
  )
}
</script>
<template>
  <div v-if="target" class="scroll gallery">
    <div class="flex-row">
      <span>{{ tx('样图 {0} 张', available.length) }}</span>
      <span v-if="data?.metrics?.sample_errors" class="warning">
        {{ tx('采样失败 {0} 次', data.metrics.sample_errors) }}
      </span>
      <div class="grow" />
      <button :disabled="loading" :title="tx('刷新样图')" @click="loadAssets">
        <RefreshCw :size="14" />
      </button>
    </div>
    <FileAvailability gallery />
    <p v-if="images.length !== available.length" class="warning" role="status">
      {{ tx('{0} 张样图读取或校验失败，已隐藏。请检查文件后刷新样图。', images.length - available.length) }}
    </p>
    <p v-if="error" class="error">{{ error }}</p>
    <p v-else-if="loading && !data" role="status">{{ tx('正在读取样图…') }}</p>
    <div v-else-if="!images.length && !folderProblem(data) && !data?.file_check?.samples" class="tip">
      <Images :size="17" />
      {{ tx('　尚无已提交的样图') }}
    </div>
    <div class="thumbs">
      <button v-for="i in available" :key="i.id" @click="view(i)" :title="describe(i)">
        <img
          v-if="i.id"
          :src="fileUrl(target.id, i)"
          :alt="tx('第 {0} 步样图', i.step)"
          loading="lazy"
          decoding="async"
          @error="unreadable.add(i.id)"
        />
        <span :title="i.prompt">
          {{ tx('步 {0} · {1}', i.step, i.manual ? tx('临时采样') : tx('提示 {0}', (i.index ?? 0) + 1)) }}
        </span>
        <small v-if="dimensions(i)">{{ dimensions(i) }}</small>
      </button>
    </div>
    <Modal v-if="open && selected" class="lightbox" :title="tx('采样对比')" @close="open = false">
      <div class="flex-row compare-options">
        <select v-model="left" :aria-label="tx('左侧样图')">
          <option v-for="item in available" :key="item.id" :value="item.id">{{ describe(item) }}</option>
        </select>
        <ArrowLeftRight :size="15" />
        <select v-model="other" :aria-label="tx('对比任务')">
          <option v-for="r in choices" :key="r.id" :value="r.id">
            {{ r.name }} · {{ display(r.adapter) }} · {{ r.id.slice(0, 7) }}
          </option>
        </select>
        <select v-model="right" :aria-label="tx('右侧样图')">
          <option value="">{{ second.length ? tx('选择对比样图') : tx('无样图') }}</option>
          <option v-for="item in second" :key="item.id" :value="item.id">{{ describe(item) }}</option>
        </select>
        <button :disabled="!alternate" class="outline" @click="side = !side">
          {{ side ? tx('滑动对比') : tx('并排对比') }}
        </button>
        <button v-if="alternate" :title="tx('单独查看')" @click="right = ''"><X :size="14" /></button>
      </div>
      <p v-if="warning" class="warning">{{ warning }}</p>
      <ImageComparison
        :left="fileUrl(target.id, selected)"
        :left-label="describe(selected)"
        :right="alternate ? fileUrl(other, alternate) : undefined"
        :right-label="alternate ? describe(alternate) : undefined"
        :side="side"
      />
    </Modal>
  </div>
</template>
<style scoped>
.gallery {
  color: var(--muted);
}
.thumbs {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.thumbs button {
  flex-direction: column;
  padding: 8px;
  border-radius: var(--radius-menu);
  border: 1px solid var(--line);
  font-size: 12px;
}
.thumbs button:enabled:hover {
  background: var(--tint-bg);
  border-color: var(--accent-line);
}
.thumbs img {
  border-radius: var(--radius);
  width: 128px;
  height: 112px;
  object-fit: contain;
  background: var(--deep);
}
.lightbox {
  width: min(92vw, 1180px);
}
.compare-options {
  flex-wrap: wrap;
  margin-bottom: 16px;
}
.compare-options select {
  flex: 1;
  min-width: 130px;
  max-width: 100%;
}
</style>
