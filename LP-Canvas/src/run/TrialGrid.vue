<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, defineAsyncComponent } from 'vue'
import { Copy, Star, FolderOutput } from '@lucide/vue'
import TrialMatrix from './TrialMatrix.vue'
import FrameGuide from './FrameGuide.vue'
import TrialThumb from './TrialThumb.vue'
import { trialMatrices } from './trialMatrix'
import { api, notify, snapshot } from '../client'
import ImageComparison from './ImageComparison.vue'
import ParamSelect from '../ui/ParamSelect.vue'
import Modal from '../ui/Modal.vue'
import type { Artifact } from './protocol'
import { fullWeightPath } from './resultInfo'
import { resolved } from '../flow/resources'
import { isBusy, variantLabel, fileLabel, trialPath, type Trial } from './trialPlan'
const CopyWeight = defineAsyncComponent(() => import('./CopyWeight.vue'))
const props = defineProps<{
  view: Trial
  files: Artifact[]
  missing?: Artifact[]
  directory: string
  single?: boolean
}>()
const emit = defineEmits<{ favorites: [number[]] }>()
const selected = ref<number>(),
  saving = ref(false),
  onlyStars = ref(false)
const files = computed(
  () => new Map([...props.files, ...(props.missing ?? [])].map((item) => [item.id, item])),
)
const sample = computed(() => props.view.plan.sample)
const activePrompt = ref(0)
const matrices = computed(() =>
  trialMatrices(props.view, files.value, onlyStars.value ? 'favorites' : activePrompt.value),
)
const busy = computed(() => isBusy(props.view))
const url = (n: number) => trialPath(props.view.run) + '/' + props.view.id + '/images/' + n
const label = (i: number) =>
  variantLabel(
    files.value,
    props.view.variants[props.view.images[i].slot],
    props.view.plan.assets,
    props.view.source,
  )
const transfer = ref<Artifact>()
const canCopy = computed(
  () =>
    !!props.view.run && !isBusy(props.view) && snapshot.value.capabilities.features.includes('weight_copy'),
)
const other = ref<number>(),
  side = ref(false)
const comparisons = computed(() => {
  if (selected.value == null) return []
  const first = props.view.images[selected.value]
  return props.view.images
    .map((img, i) => ({ img, i }))
    .filter(
      ({ img, i }) =>
        i !== selected.value &&
        img.prompt === first.prompt &&
        img.width === first.width &&
        img.height === first.height &&
        img.seed === first.seed,
    )
})
function asset(i: number) {
  const item = props.view.images[i]
  return files.value.get(props.view.variants[item.slot].asset)
}
const favorites = computed(() =>
  Array.from(new Set(props.view.favorites.map(asset).filter((f): f is Artifact => !!f))),
)
function zoom(index: number) {
  selected.value = index
  other.value = undefined
  side.value = false
}
function selectPrompt(index: number) {
  activePrompt.value = index
  onlyStars.value = false
}
async function star(i: number) {
  if (saving.value) return
  saving.value = true
  try {
    const v = await api<{ favorites: number[] }>(url(i) + '/favorite', {
      value: !props.view.favorites.includes(i),
    })
    emit('favorites', v.favorites)
  } catch (e) {
    notify(e)
  } finally {
    saving.value = false
  }
}
async function copy(i?: number) {
  const item = i == null ? undefined : props.view.images[i]
  const v = item && props.view.variants[item.slot]
  const file = v && files.value.get(v.asset)
  const prompt = item && sample.value.prompts[item.prompt]
  const value = item
    ? JSON.stringify(
        {
          weight: file
            ? fullWeightPath(props.directory, file.path)
            : v?.asset && props.view.source
              ? resolved(v.asset)
              : null,
          ...(props.view.source ? { model: props.view.source.name, group: props.view.source.group } : {}),
          strength: v?.strength,
          ...prompt,
          seed: item.seed,
          steps: sample.value.steps,
          guidance: sample.value.guidance,
          negative_prompt: sample.value.negative_prompt,
        },
        null,
        2,
      )
    : props.view.directory
  try {
    await navigator.clipboard.writeText(value)
    notify(item ? tx('已复制提示词、尺寸、种子、权重路径和强度') : tx('已复制图片目录'))
  } catch {
    notify(tx('剪贴板不可用'))
  }
}
</script>
<template>
  <div class="trial-grid">
    <div v-if="single && view.count === 1" class="one-sample">
      <div class="single-image">
        <TrialThumb
          v-if="view.images.length"
          :label="label(0)"
          :url="'/api/v1' + url(0)"
          :marked="view.favorites.includes(0)"
          :busy="busy"
          :saving="saving"
          @zoom="zoom(0)"
          @star="star(0)"
          @copy="copy(0)"
        />
        <FrameGuide
          v-else-if="busy"
          :row="sample.prompts[0]"
          :number="1"
          :multiple="false"
          review
          pending
        />
        <span v-else role="status">{{ tx('未生成样图') }}</span>
      </div>
      <aside class="sample-info">
        <strong>{{ variantLabel(files, view.variants[0], view.plan.assets, view.source) }}</strong>
        <p>
          {{ tx('{0} × {1} · 种子 {2}', sample.prompts[0].width, sample.prompts[0].height, sample.seed) }}
        </p>
        <p>{{ tx('采样 {0} 步 · 引导 {1}', sample.steps, sample.guidance) }}</p>
        <h4>{{ tx('正向提示词') }}</h4>
        <p class="caption">{{ sample.prompts[0].prompt }}</p>
        <template v-if="sample.guidance > 1 && sample.negative_prompt">
          <h4>{{ tx('负向提示词') }}</h4>
          <p class="caption">{{ sample.negative_prompt }}</p>
        </template>
        <div v-if="view.images.length" class="trial-row">
          <button class="outline" @click="copy(0)">
            <Copy :size="14" />
            {{ tx('复制生成参数') }}
          </button>
          <button class="outline" @click="copy()" :title="view.directory">
            <Copy :size="14" />
            {{ tx('复制图片目录') }}
          </button>
          <button
            v-if="canCopy && asset(0) && !missing?.includes(asset(0)!)"
            class="outline"
            @click="transfer = asset(0)"
          >
            <FolderOutput :size="14" />
            {{ tx('复制到 ComfyUI') }}
          </button>
        </div>
      </aside>
    </div>
    <template v-else>
      <div class="trial-row tools">
        <template v-if="sample.prompts.length <= 4">
          <button
            v-for="(_, n) in sample.prompts"
            :key="n"
            class="outline"
            :aria-pressed="!onlyStars && activePrompt === n"
            @click="selectPrompt(n)"
          >
            {{ tx('提示词 {0}', n + 1) }}
          </button>
        </template>
        <ParamSelect
          v-else
          :value="onlyStars ? '' : String(activePrompt)"
          :aria-label="tx('切换对比提示词')"
          @change="selectPrompt(Number(($event.target as HTMLSelectElement).value))"
        >
          <option v-if="onlyStars" disabled value="">{{ tx('选择提示词') }}</option>
          <option v-for="(p, n) in sample.prompts" :value="n" :key="n">
            {{ tx('提示词 {0} · {1}', n + 1, p.prompt.slice(0, 80)) }}
          </option>
        </ParamSelect>
        <button v-if="!busy" class="outline" :aria-pressed="onlyStars" @click="onlyStars = !onlyStars">
          <Star :size="14" />
          {{ tx('已标记 {0}', view.favorites.length) }}
        </button>
        <button class="directory" @click="copy()" :title="view.directory">
          <Copy :size="14" />
          {{ tx('对比图目录') }}
        </button>
      </div>
      <p v-if="onlyStars && !matrices.length">{{ tx('点击样图右上角的星号，可将喜欢的结果留在这里。') }}</p>
      <div v-if="onlyStars && favorites.length" class="saved-weights">
        <strong>{{ tx('已标记的权重 · {0}', favorites.length) }}</strong>
        <div v-for="file in favorites" :key="file.id" class="trial-row">
          <span>{{ fileLabel(file) }}</span>
          <button v-if="canCopy && !missing?.includes(file)" class="outline" @click="transfer = file">
            <FolderOutput :size="14" />
            {{ tx('复制到 ComfyUI') }}
          </button>
        </div>
      </div>
      <TrialMatrix
        v-for="matrix in matrices"
        :key="(onlyStars ? 'marked-' : 'prompt-') + matrix.prompt"
        :matrix="matrix"
        :source="view.source"
        :missing="missing"
        :sample="sample"
        :starred="onlyStars"
        :can-copy="canCopy"
        @transfer="transfer = $event"
      >
        <template #cell="{ index }">
          <TrialThumb
            v-if="index != null"
            :key="index"
            :label="label(index)"
            :url="'/api/v1' + url(index)"
            :marked="view.favorites.includes(index)"
            :busy="busy"
            :saving="saving"
            @zoom="zoom(index)"
            @star="star(index)"
            @copy="copy(index)"
          />
          <div v-else class="missing">
            {{ onlyStars ? tx('未标记') : busy ? tx('待生成') : tx('未生成') }}
          </div>
        </template>
      </TrialMatrix>
    </template>
    <Modal
      v-if="selected != null"
      class="trial-zoom"
      :title="label(selected)"
      @close="selected = undefined"
    >
      <div class="trial-row compare-controls" v-if="comparisons.length">
        <strong>{{ label(selected) }}</strong>
        <ParamSelect
          :value="other ?? ''"
          :aria-label="tx('右侧对比权重')"
          @change="
            other =
              ($event.target as HTMLSelectElement).value === ''
                ? undefined
                : Number(($event.target as HTMLSelectElement).value)
          "
        >
          <option value="">{{ tx('选择同种子样图对比') }}</option>
          <option v-for="item in comparisons" :key="item.i" :value="item.i">{{ label(item.i) }}</option>
        </ParamSelect>
        <button class="outline" @click="side = !side" :disabled="other == null">
          {{ side ? tx('滑动对比') : tx('并排对比') }}
        </button>
      </div>
      <ImageComparison
        :left="'/api/v1' + url(selected)"
        :left-label="label(selected)"
        :right="other == null ? undefined : '/api/v1' + url(other)"
        :right-label="other == null ? undefined : label(other)"
        :side="side"
      />
      <p class="caption">
        {{
          tx(
            '{0} · 种子 {1} · {2} × {3}',
            sample.prompts[view.images[selected].prompt].prompt,
            view.images[selected].seed,
            view.images[selected].width,
            view.images[selected].height,
          )
        }}
      </p>
    </Modal>
    <CopyWeight v-if="transfer" :run="view.run" :file="transfer" @close="transfer = undefined" />
  </div>
</template>
<style scoped>
.one-sample {
  display: grid;
  grid-template-columns: minmax(0, 1fr) clamp(256px, 28%, 360px);
  gap: 24px;
  max-width: 1400px;
  width: 100%;
  margin-inline: auto;
}
.single-image {
  border-radius: var(--radius-menu);
  height: max(208px, 100cqh);
  display: grid;
  place-items: center;
  background: var(--panel);
  border: 1px solid var(--line);
  color: var(--muted);
}
.single-image .frame-guide {
  width: 100%;
  height: 100%;
}
.single-image .trial-thumb {
  height: 100%;
}
.sample-info {
  min-width: 0;
  font-size: 13px;
  overflow-wrap: anywhere;
}
.sample-info strong {
  font-size: 16px;
  color: var(--a);
}
.sample-info h4 {
  margin: 16px 0 4px;
}
.sample-info .caption {
  white-space: pre-wrap;
}
.sample-info .trial-row {
  padding-top: 16px;
  border-top: 1px solid var(--line);
}
@container (max-width:680px) {
  .one-sample {
    grid-template-columns: minmax(0, 1fr);
    gap: 12px;
  }
  .single-image {
    height: clamp(180px, 50dvh, 520px);
  }
}
.trial-row {
  display: flex;
  gap: 6px;
  align-items: center;
  flex-wrap: wrap;
}
.caption {
  overflow-wrap: anywhere;
  color: var(--muted);
  user-select: text;
}
.trial-grid {
  min-width: 0;
  display: flex;
  flex-flow: column;
  gap: 16px;
}
.tools {
  gap: 8px;
}
.tools .outline[aria-pressed] {
  font-weight: 600;
}
.tools select {
  width: min(280px, 100%);
}
.directory {
  margin-left: auto;
  color: var(--muted);
}
.missing {
  width: 100%;
  aspect-ratio: var(--ratio);
  min-height: 88px;
  max-height: var(--cell-cap);
  display: grid;
  place-items: center;
  background: var(--panel);
  color: var(--muted);
  border: 1px dashed var(--line);
}
strong {
  font-size: 13px;
}
.trial-zoom {
  width: min(1050px, 94vw);
}
.saved-weights {
  border-radius: var(--radius-menu);
  padding: 8px 12px;
  max-height: 150px;
  overflow: auto;
  border: 1px solid var(--line);
  background: var(--panel);
}
.saved-weights .trial-row {
  justify-content: space-between;
  margin-top: 6px;
}
.compare-controls {
  margin-bottom: 12px;
}
.compare-controls select {
  max-width: 100%;
  width: auto;
}
</style>
