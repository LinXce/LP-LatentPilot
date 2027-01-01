<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { Images, RefreshCw, X, ArrowLeftRight } from '@lucide/vue'
import Modal from '../ui/Modal.vue'
import { api, notify } from '../client'
import { target, runs } from './state'
import { type Artifact, type Snapshot } from './protocol'
import { fileUrl, images, data, error, loading, loadAssets, lookup } from './assets'
import { display } from '../flow/labels'
const left = ref(''),
  right = ref(''),
  other = ref(''),
  open = ref(false),
  split = ref(50),
  side = ref(false)
const comparison = shallowRef<Artifact[]>([])
const second = computed(() =>
  other.value && target.value?.id !== other.value ? comparison.value : images.value,
)
const selected = computed(() => images.value.find((i) => i.id === left.value))
const alternate = computed(() => second.value.find((i) => i.id === right.value))
const warning = ref(''),
  screenshotError = ref('')
function view(item: Artifact) {
  left.value = item.id
  right.value = ''
  other.value = target.value!.id
  split.value = 50
  open.value = true
  screenshotError.value = ''
}
watch(
  () => target.value?.id,
  () => {
    open.value = false
    other.value = ''
    right.value = ''
  },
)
watch(other, async (k) => {
  comparison.value = []
  right.value = ''
  if (!k || k === target.value?.id) return
  try {
    const list = await lookup(k)
    if (k === other.value) {
      comparison.value = list.samples
      right.value =
        (
          list.samples.find(
            (item) => item.step === selected.value?.step && item.index === selected.value?.index,
          ) ?? list.samples.at(-1)
        )?.id || ''
    }
  } catch (e) {
    notify(e)
  }
})
watch([selected, alternate], async ([a, b]) => {
  warning.value = ''
  screenshotError.value = ''
  if (!a || !b || !target.value) return
  const diff = []
  if (a.step !== b.step) diff.push('步数')
  if (a.seed !== b.seed) diff.push('采样种子')
  if (a.width !== b.width || a.height !== b.height) diff.push('尺寸')
  if (a.ema !== b.ema) diff.push('EMA')
  try {
    const [l, r] = await Promise.all(
      [target.value.id, other.value].map((k) => api<Snapshot>('/runs/' + k + '/snapshot')),
    )
    if (a !== selected.value || b !== alternate.value) return
    if (
      l.config.components.base_model !== r.config.components.base_model ||
      (l.model_digest && r.model_digest
        ? l.model_digest !== r.model_digest
        : l.config.model.transformer !== r.config.model.transformer ||
          l.config.model.root !== r.config.model.root)
    )
      diff.push('底模')
    if ((l.initialization_digest ?? null) !== (r.initialization_digest ?? null)) diff.push('初始化文件')
    if (l.input_digest !== r.input_digest) diff.push('训练数据')
    if (l.config.training.seed !== r.config.training.seed) diff.push('训练种子')
    if (
      (l.config.sample.prompts as string[])[a.index!] !== (r.config.sample.prompts as string[])[b.index!] ||
      l.config.sample.negative_prompt !== r.config.sample.negative_prompt
    )
      diff.push('提示词')
    if (['shift', 'steps', 'guidance', 'skip_layer'].some((k) => l.config.sample[k] !== r.config.sample[k]))
      diff.push('采样设置')
    warning.value = diff.length ? '对比条件有差异 · ' + diff.join('、') : ''
  } catch {
    warning.value = '无法核对对比条件'
  }
})
function describe(a: Artifact) {
  return '步 ' + a.step + ' · 提示 ' + ((a.index ?? 0) + 1) + ' · 种子 ' + a.seed + (a.ema ? ' · EMA' : '')
}
</script>
<template>
  <div v-if="target" class="scroll gallery">
    <div class="flex-row">
      <span>已核验 {{ images.length }} 张</span>
      <span v-if="data?.metrics?.sample_errors" class="warning">
        采样失败 {{ data.metrics.sample_errors }} 次
      </span>
      <div class="grow" />
      <button :disabled="loading" title="刷新样图" @click="loadAssets"><RefreshCw :size="14" /></button>
    </div>
    <p v-if="error" class="error">{{ error }}</p>
    <div v-else-if="!images.length" class="tip">
      <Images :size="17" />
      　尚无已提交的样图
    </div>
    <div class="thumbs">
      <button v-for="i in images" :key="i.path" @click="view(i)" :title="describe(i)">
        <img
          v-if="i.id"
          :src="fileUrl(target.id, i)"
          :alt="'第 ' + i.step + ' 步样图'"
          loading="lazy"
          decoding="async"
        />
        <span>步 {{ i.step }} · 提示 {{ (i.index ?? 0) + 1 }}</span>
      </button>
    </div>
    <Modal v-if="open && selected" class="lightbox" title="采样对比" @close="open = false">
      <div class="flex-row compare-options">
        <select v-model="left" aria-label="左侧样图">
          <option v-for="item in images" :key="item.id" :value="item.id">{{ describe(item) }}</option>
        </select>
        <ArrowLeftRight :size="15" />
        <select v-model="other" aria-label="对比任务">
          <option v-for="r in runs" :key="r.id" :value="r.id">
            {{ r.name }} · {{ display(r.adapter) }} · {{ r.id.slice(0, 7) }}
          </option>
        </select>
        <select v-model="right" aria-label="右侧样图">
          <option value="">{{ second.length ? '选择对比样图' : '无样图' }}</option>
          <option v-for="item in second" :key="item.id" :value="item.id">{{ describe(item) }}</option>
        </select>
        <button :disabled="!alternate" class="outline" @click="side = !side">
          {{ side ? '滑动对比' : '并排对比' }}
        </button>
        <button v-if="alternate" title="单独查看" @click="right = ''"><X :size="14" /></button>
      </div>
      <p v-if="warning" class="warning">{{ warning }}</p>
      <p v-if="screenshotError" class="error">{{ screenshotError }}</p>
      <div class="comparison" :class="{ side: alternate && side }">
        <img
          :src="fileUrl(target.id, selected)"
          :alt="describe(selected)"
          @error="screenshotError = '样图不存在或校验未通过'"
        />
        <template v-if="alternate">
          <img
            :src="fileUrl(other, alternate)"
            :alt="describe(alternate)"
            :style="{ clipPath: side ? 'none' : 'inset(0 0 0 ' + split + '%)' }"
            @error="screenshotError = '样图不存在或校验未通过'"
          />
          <i v-if="!side" :style="{ left: split + '%' }"></i>
          <input v-if="!side" type="range" min="0" max="100" v-model.number="split" aria-label="对比位置" />
        </template>
      </div>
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
  gap: 9px;
}
.thumbs button {
  flex-direction: column;
  padding: 5px;
  border: 1px solid var(--line);
  font-size: 12px;
}
.thumbs img {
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
  margin-bottom: 15px;
}
.compare-options select {
  flex: 1;
  min-width: 130px;
  max-width: 100%;
}
.comparison {
  isolation: isolate;
  position: relative;
  display: grid;
  background: #11141a;
  height: 58dvh;
  grid-template-columns: 1fr;
  overflow: hidden;
}
.comparison img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  min-height: 0;
  min-width: 0;
  grid-area: 1 / 1;
}
.comparison.side {
  grid-template-columns: 1fr 1fr;
  gap: 4px;
}
.side img:last-child {
  grid-column: 2;
}
.comparison i {
  position: absolute;
  top: 0;
  bottom: 0;
  border-left: 2px solid white;
  box-shadow: 0 0 8px #000b;
}
.comparison input[type='range'] {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  margin: 0;
  opacity: 0;
  cursor: ew-resize;
}
</style>
