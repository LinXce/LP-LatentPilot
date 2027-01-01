<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watchPostEffect } from 'vue'
import { canvasPalette } from './canvasPalette'
import type { Block } from '../flow/types'
import type { ValueInput } from '../flow/valuePorts'
import { rasterWindow, type BufferView } from '../flow/raster'
import { color, width, height, socketY } from '../flow/visual'
import { view, doc, jump } from '../flow/editor'
import { branchCatalog } from '../flow/graph'
import { hints } from '../flow/hints'
import { snapshot, specs } from '../client'
import BlockCard from './BlockCard.vue'

const props = defineProps<{
  visible: Block[]
  rasterItems: Block[]
  zooming: boolean
  moving: Set<string>
  size: { w: number; h: number }
  picked: Set<string>
  participants: Set<string>
  sharedInputs: Map<string, ValueInput>
}>()
const layer = ref<HTMLCanvasElement>()
const hovered = ref('')
const floating = computed(() =>
  props.visible.filter((n) => props.moving.has(n.id) || n.id === hovered.value),
)
// Compute validation hints on first use in this viewport. A new workflow,
// catalog or display language invalidates the map, panning does not.
const labelFor = computed(() => {
  const flow = doc.value,
    catalog = snapshot.value,
    nodes = specs.value
  const content = new Map<string, { name: string; issues: number }>()
  return (n: Block) => {
    const hit = content.get(n.id)
    if (hit) return hit
    const spec = nodes[n.kind]
    const label = {
      name: n.label || spec?.title || n.kind,
      issues: hints(flow, n, spec, branchCatalog(flow, n, catalog).fields).length,
    }
    content.set(n.id, label)
    return label
  }
})
// A viewport-sized raster bounds GPU memory even when nodes are arbitrarily far apart.
// Keep one accessible hit target per node. Only a hovered card mounts its actual controls.
const screenScale = () => Math.min(2, window.devicePixelRatio || 1)
const ratio = ref(screenScale())
const resize = () => (ratio.value = screenScale())
window.addEventListener('resize', resize)
onBeforeUnmount(() => window.removeEventListener('resize', resize))
// Keep overscan fixed in CSS pixels. A drag only invalidates the background at its boundaries.
const buffer = computed<BufferView>((prev) => rasterWindow(view.value, props.size, props.zooming, prev))
// On smaller surfaces the software canvas hint reduces layer compositing cost.
// Leave larger buffers at browser defaults to avoid costly copies while zooming.
const pixelWidth = computed(() => Math.ceil(buffer.value.w * ratio.value))
const pixelHeight = computed(() => Math.ceil(buffer.value.h * ratio.value))
const softwareHint = computed(() => pixelWidth.value * pixelHeight.value <= 2 * 1024 * 1024)
watchPostEffect(() => {
  const el = layer.value,
    ctx = el?.getContext('2d', softwareHint.value ? { willReadFrequently: true } : undefined)
  if (!el || !ctx) return
  const { z, x, y, w: vw, h: vh } = buffer.value
  const scale = ratio.value * z
  ctx.resetTransform()
  ctx.clearRect(0, 0, el.width, el.height)
  ctx.setTransform(scale, 0, 0, scale, x * ratio.value, y * ratio.value)
  ctx.textBaseline = 'middle'
  const ink = canvasPalette.value
  const titleFont = '600 ' + Math.min(40, Math.max(24, 6 / z)) + 'px ' + ink.font
  const countFont = '600 26px ' + ink.font
  for (const n of props.rasterItems) {
    const w = width(n),
      h = height(n)
    if (
      (n.x + w) * z + x < 0 ||
      n.x * z + x > vw ||
      (n.y + h) * z + y < 0 ||
      n.y * z + y > vh ||
      props.moving.has(n.id)
    )
      continue
    const selected = props.picked.has(n.id)
    ctx.globalAlpha = selected || !doc.value.target || props.participants.has(n.id) ? 1 : 0.73
    ctx.beginPath()
    if (ink.classic) ctx.rect(n.x, n.y, w, h)
    else ctx.roundRect(n.x, n.y, w, h, 16)
    ctx.fillStyle = selected ? ink.active : ink.surface
    ctx.fill()
    if (ink.classic && !selected) {
      ctx.fillStyle = color(n.kind) + '15'
      ctx.fill()
    }
    ctx.strokeStyle = selected ? ink.accent : ink.border
    ctx.lineWidth = (selected ? 1.6 : 0.6) / z
    ctx.stroke()
    const text = labelFor.value(n)
    ctx.fillStyle = selected ? ink.selectedText : ink.text
    ctx.font = titleFont
    ctx.fillText(text.name, n.x + 17, n.y + h / 2, w - 36)
    if (text.issues) {
      ctx.fillStyle = selected && ink.classic ? ink.selectedText : ink.warning
      ctx.font = countFont
      ctx.fillText(String(text.issues), n.x + w - 34, n.y + 19)
    }
    const spec = specs.value[n.kind]
    if (!spec) continue
    for (const side of ['in', 'out'] as const) {
      const slots = side === 'in' ? spec.inputs : spec.outputs
      for (let i = 0; i < slots.length; i++) {
        const id = slots[i].id
        const shared = side === 'in' && id === 'value'
        const input = shared ? props.sharedInputs.get(n.id) : undefined
        if (shared && !input) continue
        const radius = input?.suggested ? 11 : 6
        ctx.fillStyle = color(id)
        const cx = n.x + (side === 'in' ? 0 : w)
        const cy = n.y + socketY(n, side, i, id)
        if (ink.classic || radius * scale <= 1.25) {
          ctx.fillRect(cx - radius, cy - radius, 2 * radius, 2 * radius)
        } else {
          ctx.beginPath()
          ctx.arc(cx, cy, radius, 0, Math.PI * 2)
          ctx.fill()
        }
      }
    }
  }
})
</script>
<template>
  <canvas
    ref="layer"
    class="raster"
    :key="Number(softwareHint)"
    :width="pixelWidth"
    :height="pixelHeight"
    :style="{
      left: -buffer.x / buffer.z + 'px',
      top: -buffer.y / buffer.z + 'px',
      width: buffer.w / buffer.z + 'px',
      height: buffer.h / buffer.z + 'px',
    }"
  />
  <article
    v-for="n in visible"
    :key="n.id"
    v-memo="[n, labelFor(n).name]"
    :data-node="n.id"
    class="tiny-hit"
    :aria-label="labelFor(n).name"
    tabindex="0"
    :title="labelFor(n).name"
    :style="{ left: n.x + 'px', top: n.y + 'px', width: width(n) + 'px', height: height(n) + 'px' }"
    @pointerenter="hovered = n.id"
    @keydown.enter="jump(n.id)"
    @dblclick.stop="jump(n.id)"
  />
  <BlockCard
    v-for="hover in floating"
    :key="'hover-' + hover.id"
    :n="hover"
    :chosen="picked.has(hover.id)"
    :active="participants.has(hover.id)"
    :shared-input="sharedInputs.get(hover.id)"
    compact
    @pointerleave="hovered = ''"
  />
</template>
<style scoped>
.tiny-hit,
.raster {
  position: absolute;
}
.raster {
  pointer-events: none;
}
.tiny-hit {
  cursor: grab;
}
.tiny-hit:focus-visible {
  outline: 6px solid var(--a);
}
</style>
