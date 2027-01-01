<script setup lang="ts">
import { computed, ref, watchPostEffect } from 'vue'
import type { Block } from '../flow/types'
import { bounds, color, width, height } from '../flow/visual'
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
  return {
    left: x - view.value.x * ratio + 'px',
    top: y - view.value.y * ratio + 'px',
    width: props.size.w * ratio + 'px',
    height: props.size.h * ratio + 'px',
  }
})
// Geometry and selection are independent of pan/zoom. Move only the viewport marker.
watchPostEffect(() => {
  const ctx = layer.value?.getContext('2d')
  if (!ctx) return
  const { x, y, s } = mapping.value
  ctx.setTransform(scale, 0, 0, scale, 0, 0)
  ctx.clearRect(0, 0, widthPx, heightPx)
  for (const n of props.items) {
    ctx.fillStyle = color(n.kind)
    ctx.globalAlpha = props.picked.has(n.id) ? 0.94 : 0.42
    ctx.fillRect(x + n.x * s, y + n.y * s, Math.max(0.9, width(n) * s), Math.max(0.9, height(n) * s))
  }
})
function recenter(e: PointerEvent) {
  const canvas = layer.value!
  if (e.type === 'pointerdown') canvas.setPointerCapture(e.pointerId)
  else if (!canvas.hasPointerCapture(e.pointerId)) return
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
</script>
<template>
  <div class="hud mini">
    <canvas
      ref="layer"
      aria-label="工作流缩略图"
      :width="widthPx * scale"
      :height="heightPx * scale"
      @pointerdown.stop="recenter"
      @pointermove.stop="recenter"
    />
    <div :style="rect" />
  </div>
</template>
<style scoped>
.mini {
  overflow: hidden;
}
.mini canvas {
  width: 100%;
  height: 100%;
  touch-action: none;
}
.mini > div {
  pointer-events: none;
  position: absolute;
  border: 1px solid var(--a);
  background: var(--tint-bg);
}
</style>
