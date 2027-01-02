<script setup lang="ts">
import { display } from '../flow/labels'
import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { Copy, Check } from '@lucide/vue'
import { api } from '../http'
import type { Params } from '../flow/types'
import { message } from './state'
import { sourceOf, type Photo } from './gallery'
import { previewLabels, type TagChange, type DatasetEdit } from '../flow/datasetEdits'

const props = defineProps<{ photo: Photo; gallery: string; params: Params; edits?: DatasetEdit[] }>()
const rules = computed(() => props.edits?.filter((v): v is TagChange => 'action' in v) ?? [])
const changed = computed(() => previewLabels(text.value, rules.value))
const text = ref('')
const file = ref('')
const warning = ref('')
const copied = ref<'idle' | 'copied' | 'manual'>('idle')
const mode = ref('')
const variants = ref<string[]>([])
const automatic = computed(() => props.params['data.caption_format'] === 'auto')
const fixed = computed(() => props.params['data.caption_format'] === 'fixed')
const source = computed(() => sourceOf(props.gallery, props.photo.id))
const tags = computed(() => {
  if ((mode.value || props.params['data.caption_format']) !== 'tags' || text.value.length > 4000) return []
  const words = text.value
    .split(',')
    .map((v) => v.trim())
    .filter(Boolean)
  return words.length < 160 ? words : []
})
watch(
  [source, () => props.params['data.fixed_caption']],
  async (_, __, cleanup) => {
    copied.value = 'idle'
    text.value = file.value = warning.value = mode.value = ''
    variants.value = []
    if (props.photo.state === 'conflict') {
      warning.value = tx('同一目录有多个同名图片或标签文件，请检查文件名。')
    } else if (fixed.value) {
      text.value = String(props.params['data.fixed_caption'] ?? '').trim()
      if (!text.value) warning.value = tx('还没有填写固定提示词')
    } else if (props.photo.state === 'missing') {
      warning.value = tx(
        '缺少同名 {0} 文本标签文件',
        automatic.value ? '.txt / .json / .caption' : (props.params['data.caption_extension'] ?? '.txt'),
      )
    } else {
      const controller = new AbortController()
      const { signal } = controller
      cleanup(() => controller.abort())
      try {
        const result = await api<{
          name: string
          text: string
          mode?: string
          variants?: string[]
          warning?: string
        }>(source.value + '/caption', undefined, true, signal)
        if (signal.aborted) return
        text.value = result.text
        file.value = result.name
        mode.value = result.mode ?? ''
        variants.value = result.variants ?? []
        warning.value = result.warning ?? ''
      } catch (e) {
        if (!signal.aborted) warning.value = message(e)
      }
    }
  },
  { immediate: true },
)

async function copy() {
  const key = source.value
  try {
    await navigator.clipboard.writeText(text.value)
    if (key === source.value) copied.value = 'copied'
  } catch {
    if (key === source.value) copied.value = 'manual'
  }
}
</script>

<template>
  <section class="gallery-caption">
    <div class="gallery-caption-head">
      <strong>{{ fixed ? tx('固定提示词') : tx('文本标签') }}</strong>
      <span v-if="tags.length">{{ tx('{0} 个', tags.length) }}</span>
      <button
        v-if="text"
        type="button"
        @click="copy"
        :aria-label="fixed ? tx('复制固定提示词') : tx('复制文本标签')"
      >
        <Check v-if="copied === 'copied'" :size="14" />
        <Copy v-else :size="14" />
        {{ copied === 'copied' ? tx('已复制') : tx('复制') }}
      </button>
    </div>
    <small v-if="file" :title="file">{{ file }}</small>
    <strong v-if="mode">{{ tx('自动识别') }} · {{ display(mode) }}</strong>
    <template v-if="variants.length">
      <small>{{ tx('训练时等概率选一条，验证时使用第一条。') }}</small>
      <div v-for="(item, i) in variants" :key="i" class="gallery-text" dir="auto">{{ item }}</div>
      <small>{{ tx('原始内容') }}</small>
    </template>
    <template v-if="text && rules.length && (!automatic || mode === 'tags')">
      <strong>{{ tx('应用规则后') }}</strong>
      <div class="gallery-text" dir="auto">{{ changed || tx('标签会被清空，请调整规则') }}</div>
      <small>{{ tx('原始内容') }}</small>
    </template>
    <p v-if="copied === 'manual'" role="status">{{ tx('请手动选择下方文本并复制') }}</p>
    <p v-if="warning" class="gallery-warning" role="status">{{ warning }}</p>
    <p v-else-if="!text" role="status">{{ tx('正在读取标签…') }}</p>
    <div v-else-if="tags.length && copied !== 'manual'" class="gallery-tags">
      <span v-for="(tag, i) in tags" :key="i">{{ tag }}</span>
    </div>
    <div v-else class="gallery-text" dir="auto">{{ text }}</div>
  </section>
</template>
