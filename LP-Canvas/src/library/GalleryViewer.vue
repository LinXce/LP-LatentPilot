<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { usePhotoZoom } from './photoZoom'
import { ChevronLeft, ChevronRight, Maximize, ZoomIn, ZoomOut } from '@lucide/vue'
import Modal from '../ui/Modal.vue'
import { sourceOf, type Photo, type Thumb } from './gallery'

const props = defineProps<{
  gallery: string
  photo: Photo
  thumb?: Thumb
  position: number
  total: number
  busy: boolean
}>()
const emit = defineEmits<{ close: []; step: [by: -1 | 1] }>()
const failed = ref(false)
const viewport = ref<HTMLDivElement>()
const { ready, factor, transform, reset, clear, loaded, zoom, wheel, begin, move, end } =
  usePhotoZoom(viewport)
function keydown(event: KeyboardEvent) {
  if (event.defaultPrevented || event.isComposing || event.ctrlKey || event.metaKey || event.altKey) return
  if (event.key === 'ArrowLeft') emit('step', -1)
  else if (event.key === 'ArrowRight') emit('step', 1)
  else if (['+', '='].includes(event.key)) zoom(1.25)
  else if (event.key === '-') zoom(0.8)
  else if (event.key === '0') reset()
  else return
  event.preventDefault()
  event.stopPropagation()
}
const url = computed(() => '/api/v1' + sourceOf(props.gallery, props.photo.id) + '/large')
watch(url, () => {
  failed.value = false
  clear()
})
</script>

<template>
  <Teleport to="body">
    <Modal
      class="gallery-viewer"
      :title="tx('查看大图')"
      focus-close
      @close="emit('close')"
      @keydown="keydown"
    >
      <template #heading>
        <span :title="photo.name">{{ photo.name }}</span>
      </template>
      <div
        class="gallery-stage"
        ref="viewport"
        :class="{ expanded: factor > 1 }"
        @wheel.prevent.stop="wheel"
        @pointerdown="begin"
        @pointermove="move"
        @pointerup="end"
        @lostpointercapture="end"
        @pointercancel="end"
        @dblclick="factor > 1 ? reset() : zoom(2, $event)"
      >
        <div v-if="failed || thumb?.error" role="alert">
          {{ thumb?.error ?? tx('大图加载失败，请关闭大图后刷新列表。') }}
        </div>
        <template v-else>
          <div v-if="!ready" role="status">{{ tx('正在加载大图…') }}</div>
          <img
            :key="url"
            :src="url"
            :alt="photo.name"
            :class="{ ready }"
            :style="{ transform }"
            draggable="false"
            :title="tx('滚轮缩放，放大后拖动，双击放大或复原')"
            @load="loaded"
            @error="failed = true"
          />
        </template>
      </div>
      <template #footer>
        <span v-if="thumb?.url" class="gallery-dimensions">{{ thumb.width }} × {{ thumb.height }}</span>
        <div class="gallery-zoom">
          <button
            type="button"
            :disabled="!ready || factor <= 1"
            :title="tx('缩小（−）')"
            :aria-label="tx('缩小')"
            @click="zoom(0.8)"
          >
            <ZoomOut :size="16" />
          </button>
          <span>{{ Math.round(factor * 100) }}%</span>
          <button
            type="button"
            :disabled="!ready || factor >= 8"
            :title="tx('放大（+）')"
            :aria-label="tx('放大')"
            @click="zoom(1.25)"
          >
            <ZoomIn :size="16" />
          </button>
          <button
            type="button"
            :disabled="!ready || factor <= 1"
            :title="tx('适应窗口（0）')"
            :aria-label="tx('适应窗口')"
            @click="reset"
          >
            <Maximize :size="16" />
          </button>
        </div>
        <div class="grow" />
        <button
          type="button"
          :aria-label="tx('上一张')"
          :title="tx('上一张（←）')"
          :disabled="busy || position <= 1"
          @click="emit('step', -1)"
        >
          <ChevronLeft :size="18" />
        </button>
        <span aria-live="polite">{{ position }} / {{ total }}</span>
        <button
          type="button"
          :aria-label="tx('下一张')"
          :title="tx('下一张（→）')"
          :disabled="busy || position >= total"
          @click="emit('step', 1)"
        >
          <ChevronRight :size="18" />
        </button>
      </template>
    </Modal>
  </Teleport>
</template>

<style>
.modal.gallery-viewer {
  width: min(1500px, 96vw);
  height: 94dvh;
  --modal-cap: 96dvh;
}
.gallery-viewer > .modal-content {
  padding: 0;
  flex: 1;
  overflow: hidden;
}
.gallery-viewer > header strong {
  flex-shrink: 0;
}
.gallery-viewer > header span {
  font-size: 13px;
  color: var(--muted);
  user-select: text;
}
.gallery-stage {
  display: grid;
  place-items: center;
  grid-template: 100% / 100%;
  height: 100%;
  overflow: hidden;
  touch-action: none;
  user-select: none;
  background: var(--bg);
  color: var(--muted);
  text-align: center;
}
.gallery-stage > * {
  grid-area: 1/1;
}
.gallery-stage img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  cursor: zoom-in;
  visibility: hidden;
}
.gallery-stage img.ready {
  visibility: visible;
}
@media (prefers-reduced-motion: no-preference) {
  .gallery-stage img.ready {
    animation: photo-in 125ms ease-out;
  }
  @keyframes photo-in {
    from {
      opacity: 0.45;
    }
  }
}
.gallery-stage.expanded img {
  cursor: grab;
}
.gallery-stage.expanded img:active {
  cursor: grabbing;
}
.gallery-zoom {
  display: flex;
  align-items: center;
  gap: 4px;
}
.gallery-zoom span {
  text-align: center;
  min-width: 42px;
  font: 12px var(--mono);
}
.gallery-zoom button {
  padding: 6px;
}
.gallery-viewer > footer {
  font-size: 13px;
  padding: 9px 14px;
}
@media (max-width: 490px) {
  .gallery-viewer .gallery-dimensions {
    display: none;
  }
  .gallery-viewer > footer {
    gap: 2px;
    flex-wrap: wrap;
    padding: 6px;
  }
  .gallery-viewer > footer button {
    padding-inline: 4px;
  }
  .gallery-zoom {
    gap: 0;
  }
}
</style>
