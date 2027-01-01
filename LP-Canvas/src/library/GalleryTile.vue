<script setup lang="ts">
import { computed } from 'vue'
import { ImageOff, ZoomIn } from '@lucide/vue'
import { tx } from '../i18n/core.ts'
import { filters, issues, type Photo, type Thumb } from './gallery'

const props = defineProps<{
  photo: Photo
  selected: boolean
  edit?: 'exclude' | 'crop'
  thumbs: ReadonlyMap<number, Thumb>
}>()
defineEmits<{ select: []; open: [] }>()
// Subscribe to this photo's thumbnail only. Loading a neighbour should
// not require rendering the other cells, caption, or crop controls.
const thumb = computed(() => props.thumbs.get(props.photo.id))
</script>
<template>
  <div
    :data-photo="photo.id"
    class="gallery-tile"
    :class="{
      selected,
      excluded: edit === 'exclude',
    }"
  >
    <button
      class="gallery-select"
      type="button"
      :aria-pressed="selected"
      :aria-label="photo.name"
      :title="photo.name"
      aria-keyshortcuts="ArrowUp ArrowDown ArrowLeft ArrowRight Home End PageUp PageDown Enter"
      :tabindex="selected ? 0 : -1"
      @click="$emit('select')"
      @dblclick="$emit('open')"
    >
      <span class="gallery-thumb">
        <img v-if="thumb?.url" :src="thumb?.url" alt="" draggable="false" decoding="async" />
        <ImageOff v-else-if="thumb?.error" />
        <span v-if="edit" class="gallery-flag">
          {{ edit === 'exclude' ? tx('已排除') : tx('已裁切') }}
        </span>
        <span v-else-if="photo.state === 'missing' || photo.state === 'conflict'" class="gallery-flag">
          {{ filters[photo.state] }}
        </span>
        <span v-else-if="photo.issues?.length" class="gallery-flag">
          {{ issues[photo.issues[0]] }}
        </span>
      </span>
      <span class="gallery-filename" dir="rtl">
        <bdi>{{ photo.name }}</bdi>
      </span>
      <small v-if="thumb?.url">{{ thumb?.width }} × {{ thumb?.height }}</small>
      <small v-else>{{ thumb?.error ? tx('无法预览') : '…' }}</small>
    </button>
    <button
      type="button"
      class="gallery-enlarge"
      :tabindex="selected ? 0 : -1"
      :aria-label="tx('查看大图 {0}', photo.name)"
      :title="tx('查看大图')"
      @click="$emit('open')"
    >
      <ZoomIn :size="16" />
    </button>
  </div>
</template>
