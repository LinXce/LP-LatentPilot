<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { RotateCcw } from '@lucide/vue'
import { api, snapshot } from '../client'
import { message } from './state'
import type { DatasetEdit, Crop } from '../flow/datasetEdits'
import ParamSelect from '../ui/ParamSelect.vue'

const props = defineProps<{
  edits: DatasetEdit[]
  source: string
  name: string
  image?: string
  defaults?: Record<string, unknown>
}>()
const emit = defineEmits<{ change: [changes: DatasetEdit[]] }>()
const models = computed(() => snapshot.value.capabilities.components.base_models)
const model = ref(String(props.defaults?.model || models.value?.[0]?.id || 'moss_image_base'))
const buckets = ref(props.defaults?.['data.buckets'] !== false)
const useMP = ref(!!props.defaults?.['data.megapixels'])
const mp = ref(Number(props.defaults?.['data.megapixels'] ?? 1))
const edge = ref(Number(props.defaults?.['data.resolution'] ?? 1024))
const position = computed(() =>
  props.edits.find((v): v is Crop => 'image' in v && v.image.toLowerCase() === props.name.toLowerCase()),
)
const x = computed(() => position.value?.x ?? 0.5)
const y = computed(() => position.value?.y ?? 0.5)
const shape = ref<{ bucket: number[]; size: number[]; crop: number[] }>()
const warning = ref('')
const options = computed(() => ({
  'data.buckets': buckets.value,
  model: model.value,
  ...(useMP.value ? { 'data.megapixels': mp.value } : { 'data.resolution': edge.value }),
}))
watch(
  [() => props.source, options],
  ([source, settings], _, cleanup) => {
    shape.value = undefined
    warning.value = ''
    const abort = new AbortController()
    const timer = window.setTimeout(async () => {
      try {
        const result = await api<NonNullable<typeof shape.value>>(
          source + '/preview',
          settings,
          true,
          abort.signal,
        )
        if (!abort.signal.aborted) shape.value = result
      } catch (e) {
        if (!abort.signal.aborted) warning.value = message(e)
      }
    }, 90)
    cleanup(() => {
      abort.abort()
      clearTimeout(timer)
    })
  },
  { immediate: true },
)
const ratio = computed(() => (shape.value ? shape.value.bucket[0] / shape.value.bucket[1] : 1))
const adjustable = computed(() => {
  const s = shape.value
  if (!s) return ''
  return s.size[0] > s.crop[2] - s.crop[0] ? 'x' : s.size[1] > s.crop[3] - s.crop[1] ? 'y' : ''
})
function change(patch?: Partial<Crop>) {
  const list = props.edits.filter((v) => v !== position.value)
  if (patch) {
    const v = { image: props.name, ...position.value, ...patch }
    if (v.x === 0.5) delete v.x
    if (v.y === 0.5) delete v.y
    if (!v.exclude) delete v.exclude
    if (Object.keys(v).length > 1) list.push(v)
  }
  emit('change', list)
}
</script>
<template>
  <div class="adjust-image">
    <div class="crop-preview" :class="{ excluded: position?.exclude }">
      <img
        v-if="shape && image"
        :src="image"
        :alt="tx('裁切预览 {0}', name)"
        :style="{
          aspectRatio: String(ratio),
          width: 'min(100%, ' + 176 * ratio + 'px)',
          objectPosition: x * 100 + '% ' + y * 100 + '%',
        }"
      />
      <small v-else>{{ warning || tx('读取分桶…') }}</small>
    </div>
    <div class="recipe-row">
      <strong>
        {{
          position?.exclude
            ? tx('已排除')
            : shape
              ? tx('分桶 {0}', shape.bucket.join(' × '))
              : tx('分桶预览')
        }}
      </strong>
      <button type="button" :disabled="!position" @click="change()">
        <RotateCcw :size="13" />
        {{ tx('还原本图') }}
      </button>
    </div>
    <label v-if="adjustable" class="recipe-slider">
      {{ adjustable === 'x' ? tx('左右位置') : tx('上下位置') }}
      <input
        type="range"
        min="0"
        max="1"
        step=".01"
        :value="adjustable === 'x' ? x : y"
        :disabled="position?.exclude"
        @input="change({ [adjustable]: Number(($event.target as HTMLInputElement).value) })"
      />
      <output>{{ Math.round((adjustable === 'x' ? x : y) * 100) }}%</output>
    </label>
    <label>
      <input
        type="checkbox"
        :checked="position?.exclude"
        @change="change({ exclude: !position?.exclude })"
      />
      {{ tx('排除此图') }}
    </label>
    <details>
      <summary>
        {{
          tx('预览设置 · {0} · {1}', useMP ? mp + ' MP' : edge + ' px', buckets ? tx('按比例') : tx('方形'))
        }}
      </summary>
      <ParamSelect
        :aria-label="tx('预览底模')"
        :value="model"
        @change="model = ($event.target as HTMLSelectElement).value"
      >
        <option v-for="base in models" :key="base.id" :value="base.id">{{ base.label }}</option>
      </ParamSelect>
      <div class="recipe-row">
        <label>
          <input type="checkbox" v-model="buckets" />
          {{ tx('按比例分桶') }}
        </label>
        <label>
          <input type="checkbox" v-model="useMP" />
          MP
        </label>
        <input
          v-if="useMP"
          type="number"
          v-model.number="mp"
          min="0.004096"
          max="4.194304"
          step=".01"
          :aria-label="tx('预览 MP')"
        />
        <input
          v-else
          type="number"
          v-model.number="edge"
          min="64"
          max="2048"
          step="16"
          :aria-label="tx('预览分辨率')"
        />
      </div>
      <small>{{ tx('此处仅预览。训练按「数据集处理」的分辨率与分桶应用裁切位置。') }}</small>
    </details>
  </div>
</template>
<style scoped>
.adjust-image {
  display: grid;
  gap: 9px;
  font-size: 13px;
  min-width: 0;
}
.crop-preview {
  display: grid;
  place-items: center;
  background: var(--surface);
  border: 1px solid var(--line);
  min-height: 96px;
  padding: 6px;
  border-radius: var(--radius);
}
.crop-preview img {
  object-fit: cover;
  display: block;
  max-width: 100%;
}
.excluded img {
  opacity: 0.45;
  filter: grayscale(1);
}
.recipe-row,
.recipe-slider {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  min-width: 0;
}
.recipe-row input[type='number'] {
  width: 78px;
}
.recipe-slider input {
  min-width: 0;
  flex: 1;
}
output {
  font-variant-numeric: tabular-nums;
  min-width: 4ch;
  text-align: right;
}
summary,
button {
  cursor: pointer;
  color: var(--a);
}
summary {
  padding: 5px 0;
}
details[open] > * {
  margin-bottom: 7px;
}
small {
  color: var(--muted);
}
</style>
