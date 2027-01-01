<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onBeforeUnmount, ref, watchPostEffect } from 'vue'
import { frameTask } from '../frame'
import type { Block } from '../flow/types'
import { bounds, color, width, height } from '../flow/visual'
import { classic } from '../theme'
import { view } from '../flow/editor'
const props = defineProps<{ items: Block[]; picked: Set<string>; size: { w: number; h: number } }>()
const layer = ref<HTMLCanvasElement>()
const widthPx = 119,
  heightPx = 74,
  scale = 2
const mapping = computed(() => {
  const b = bounds(props.items)
  const s = Math.min((widthPx - 8) / b.w, (heightPx - 8) / b.h)
  return { s, x: widthPx / 2 - (b.x + b.w / 2) * s, y: heightPx / 2 - (b.y + b.h / 2) * s }
})
const rect = computed(() => {
  const { x, y, s } = mapping.value
  const ratio = s / view.value.zoom
  const left = Math.max(0, x - view.value.x * ratio)
  const top = Math.max(0, y - view.value.y * ratio)
  const right = Math.max(0, widthPx - x + (view.value.x - props.size.w) * ratio)
  const bottom = Math.max(0, heightPx - y + (view.value.y - props.size.h) * ratio)
  // A fully visible workflow needs no frame. Hide it if panned completely out of view as well.
  if (!(left || top || right || bottom) || left + right >= widthPx || top + bottom >= heightPx) return
  return { left: left + 'px', top: top + 'px', right: right + 'px', bottom: bottom + 'px' }
})
// Geometry and selection are independent of pan/zoom. Move only the viewport marker.
watchPostEffect(() => {
  const ctx = layer.value?.getContext('2d')
  if (!ctx) return
  const { x, y, s } = mapping.value
  ctx.setTransform(scale, 0, 0, scale, 0, 0)
  ctx.clearRect(0, 0, widthPx, heightPx)
  const { items, picked } = props
  const square = classic.value
  let previousAlpha = 0
  for (const n of items) {
    ctx.fillStyle = color(n.kind)
    const alpha = picked.has(n.id) ? 0.94 : 0.42
    if (alpha !== previousAlpha) {
      ctx.globalAlpha = alpha
      previousAlpha = alpha
    }
    const left = x + n.x * s,
      top = y + n.y * s
    const w = Math.max(0.9, width(n) * s),
      h = Math.max(0.9, height(n) * s)
    // At this size the two corner radii would consume the entire mark.
    if (square || Math.min(w, h) <= 4) ctx.fillRect(left, top, w, h)
    else {
      ctx.beginPath()
      ctx.roundRect(left, top, w, h, 2)
      ctx.fill()
    }
  }
})
function recenter(e: PointerEvent) {
  const canvas = layer.value!
  const r = canvas.getBoundingClientRect(),
    { x, y, s } = mapping.value
  const gx = (((e.clientX - r.x) * widthPx) / r.width - x) / s,
    gy = (((e.clientY - r.y) * heightPx) / r.height - y) / s
  view.value = {
    ...view.value,
    x: props.size.w / 2 - gx * view.value.zoom,
    y: props.size.h / 2 - gy * view.value.zoom,
  }
}
const preview = frameTask(recenter)
function navigate(e: PointerEvent) {
  const canvas = layer.value!
  if (e.type === 'pointerdown') {
    if (e.button || !e.isPrimary) return
    canvas.setPointerCapture(e.pointerId)
  } else if (!canvas.hasPointerCapture(e.pointerId)) return
  preview.schedule(e)
  if (e.type !== 'pointermove') preview.flush()
}
onBeforeUnmount(preview.cancel)
</script>
<template>
  <div class="hud mini">
    <canvas
      ref="layer"
      :aria-label="tx('工作流缩略图')"
      :width="widthPx * scale"
      :height="heightPx * scale"
      @pointerdown.stop="navigate"
      @pointermove.stop="navigate"
      @pointerup.stop="navigate"
      @lostpointercapture.stop="preview.cancel"
      @pointercancel.stop="preview.cancel"
    />
    <div v-if="rect" :style="rect" />
  </div>
</template>
<style scoped>
.mini {
  box-sizing: content-box;
  overflow: clip;
}
.mini canvas {
  display: block;
  width: 100%;
  height: 100%;
  touch-action: none;
}
.mini > div {
  pointer-events: none;
  position: absolute;
  border-radius: var(--radius-xs);
  border: 1px solid var(--a);
  background: var(--tint-bg);
}
</style>
