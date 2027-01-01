<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref } from 'vue'
import { Copy, Star, Maximize2, ImageOff } from '@lucide/vue'
defineProps<{
  label: string
  url: string
  marked: boolean
  busy: boolean
  saving: boolean
}>()
defineEmits<{ zoom: []; star: []; copy: [] }>()
const broken = ref(false)
</script>
<template>
  <article class="trial-thumb" :class="{ marked }">
    <button
      class="preview"
      :disabled="broken"
      @click="$emit('zoom')"
      :aria-label="tx('放大 {0}', label)"
      :title="label"
    >
      <span v-if="broken">
        <ImageOff :size="18" />
        {{ tx('图片不可用') }}
      </span>
      <img v-else :src="url" loading="lazy" decoding="async" :alt="label" @error="broken = true" />
      <Maximize2 v-if="!broken" :size="15" />
    </button>
    <button
      v-if="!busy"
      class="mark"
      :aria-pressed="marked"
      :aria-label="tx('标记 {0}', label)"
      :title="tx('标记此图')"
      :disabled="saving"
      @click="$emit('star')"
    >
      <Star :size="16" :fill="marked ? 'currentColor' : 'none'" />
    </button>
    <button
      class="copy"
      :aria-label="tx('复制生成参数 · {0}', label)"
      :title="tx('复制该图的生成参数')"
      @click="$emit('copy')"
    >
      <Copy :size="15" />
    </button>
  </article>
</template>
<style scoped>
.trial-thumb {
  border-radius: var(--radius);
  position: relative;
  background: var(--panel);
  width: 100%;
  min-height: 88px;
  aspect-ratio: var(--ratio);
  max-height: var(--cell-cap);
}
.preview {
  position: absolute;
  inset: 0;
  display: block;
  width: 100%;
  height: 100%;
  padding: 0;
  border: 0;
  color: var(--muted);
  cursor: zoom-in;
}
.preview span {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
}
.preview img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.preview > svg,
.mark,
.copy {
  position: absolute;
  display: grid;
  place-items: center;
  border-radius: var(--radius-sm);
  background: #000a;
  border: 0;
  width: 28px;
  height: 28px;
  padding: 6px;
  color: white;
}
.preview > svg {
  bottom: 6px;
  right: 6px;
  pointer-events: none;
}
.mark {
  top: 6px;
  right: 6px;
}
.mark[aria-pressed='true'] {
  opacity: 1;
  background: var(--klein);
  color: white;
}
.copy {
  bottom: 6px;
  left: 6px;
}
.mark:hover,
.copy:hover,
.mark:focus-visible,
.copy:focus-visible {
  color: white;
  background: var(--klein);
}
@media (hover: hover) {
  .preview > svg,
  .copy,
  .mark:not([aria-pressed='true']) {
    opacity: 0;
  }
  article:is(:hover, :focus-within) :is(.preview > svg, .copy, .mark) {
    opacity: 1;
  }
}
@media (prefers-reduced-motion: no-preference) {
  .preview > svg {
    transition: opacity 0.15s;
  }
}
</style>
