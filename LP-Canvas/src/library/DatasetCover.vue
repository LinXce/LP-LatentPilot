<script setup lang="ts">
import { computed } from 'vue'
import { motion } from '../theme'
import type { DatasetPreview } from './datasetHover'

const props = defineProps<DatasetPreview>()
const layout = computed(() => {
  const { node, stage, image } = props
  const padding = 8
  const gap = 12
  const width = Math.min(202, stage.width - 2 * padding)
  const height = Math.min(
    194,
    stage.height - 2 * padding - 40,
    Math.max(72, Math.round(((width - 14) * image.height) / image.width)),
  )
  if (width < 110 || height < 55) return
  const total = height + 40
  const top = node.top - stage.top
  const left = node.left - stage.left
  const right = node.right - stage.left + gap
  const bottom = node.bottom - stage.top + gap
  const edgeX = stage.width - width - padding
  const edgeY = stage.height - total - padding
  const clamp = (v: number, max: number) => Math.max(padding, Math.min(v, max))
  const cx = clamp(left + (node.width - width) / 2, edgeX)
  const cy = clamp(top + (node.height - total) / 2, edgeY)
  const positions = [
    [right, cy],
    [left - gap - width, cy],
    [cx, bottom],
    [cx, top - total - gap],
  ].filter(([x, y]) => x >= padding && x <= edgeX && y >= padding && y <= edgeY)
  // Test at most four spots once on reveal, without measuring every graph node.
  const free = positions.find(
    ([x, y]) =>
      !document
        .elementFromPoint(stage.left + x + width / 2, stage.top + y + total / 2)
        ?.closest('[data-node], .hud, .bundle'),
  )
  const [x, y] = free ?? positions[0] ?? [stage.right - node.right >= left ? edgeX : padding, cy]
  return { left: x + 'px', top: y + 'px', width: width + 'px', '--thumb-height': height + 'px' }
})
</script>
<template>
  <figure v-if="layout" class="dataset-hover" :class="{ motion }" :style="layout" aria-hidden="true">
    <img :src="image.url" :alt="image.name" draggable="false" />
    <figcaption>
      <span>{{ image.name }}</span>
      <small>{{ image.width }} × {{ image.height }}</small>
    </figcaption>
  </figure>
</template>
<style scoped>
.dataset-hover {
  position: absolute;
  z-index: 4;
  pointer-events: none;
  margin: 0;
  padding: 6px;
  border: 1px solid var(--accent-line);
  border-radius: var(--radius);
  background: var(--surface);
  box-shadow: var(--shadow-dialog);
  cursor: inherit;
}
.dataset-hover img {
  display: block;
  width: 100%;
  height: var(--thumb-height);
  object-fit: contain;
  border-radius: var(--radius-xs);
  background: var(--panel);
}
figcaption {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  height: 26px;
  padding: 5px 2px 0;
  font-size: 12px;
  white-space: nowrap;
}
figcaption span {
  overflow: hidden;
  text-overflow: ellipsis;
  color: var(--fg);
}
figcaption small {
  color: var(--sub);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}
@media (prefers-reduced-motion: no-preference) {
  .dataset-hover.motion {
    animation: show-cover 120ms ease-out;
  }
}
@keyframes show-cover {
  from {
    opacity: 0;
    transform: translateY(3px);
  }
}
</style>
