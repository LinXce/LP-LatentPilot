<script setup lang="ts">
import { computed, ref, watchPostEffect } from 'vue'
import { offline, modelKey } from '../flow/graph'
import { branchIndex } from '../flow/branches'
import { bounds, width, height, color, pinAt, curve } from '../flow/visual'
import { display } from '../flow/labels'
import type { Workflow } from '../flow/types'
const props = defineProps<{ graph: Workflow }>()
const preview = ref<HTMLCanvasElement>()
const models = computed(() =>
  [
    ...new Set(
      props.graph.nodes
        .filter((n) => n.kind === 'model')
        .map((n) => display(n.params[modelKey] ?? 'moss_image_base')),
    ),
  ].join('、'),
)
// Render the saved graph, never touching the live viewport. One canvas also
// keeps a large workflow from adding thousands of controls to the dialog.
watchPostEffect(() => {
  const el = preview.value,
    ctx = el?.getContext('2d')
  if (!el || !ctx) return
  const w = props.graph
  const b = bounds(w.nodes),
    s = Math.min((el.width - 90) / b.w, (el.height - 72) / b.h)
  const nodes = branchIndex(w).byId
  ctx.resetTransform()
  ctx.clearRect(0, 0, el.width, el.height)
  ctx.setTransform(s, 0, 0, s, el.width / 2 - (b.x + b.w / 2) * s, el.height / 2 - (b.y + b.h / 2) * s)
  ctx.lineWidth = 2.5 / s
  ctx.globalAlpha = 0.78
  for (const e of w.edges) {
    const a = nodes.get(e.source)!,
      z = nodes.get(e.target)!
    ctx.strokeStyle = color(e.out)
    const path = curve(
      pinAt(a, offline.capabilities.nodes[a.kind], { node: a.id, side: 'out', id: e.out }),
      pinAt(z, offline.capabilities.nodes[z.kind], { node: z.id, side: 'in', id: e.port }),
    )
    ctx.stroke(new Path2D(path))
  }
  for (const n of w.nodes) {
    ctx.fillStyle = color(n.kind)
    ctx.globalAlpha = w.target === n.id ? 0.95 : 0.22
    ctx.fillRect(n.x, n.y, width(n), height(n))
    ctx.globalAlpha = 1
    ctx.fillRect(n.x, n.y, width(n), Math.min(26, height(n)))
  }
})
</script>
<template>
  <canvas
    v-if="graph.nodes.length"
    ref="preview"
    class="flow-preview"
    width="996"
    height="380"
    aria-label="已保存工作流的节点与连线"
  />
  <p v-else>空白工作流</p>
  <dl class="record-fields">
    <template v-if="models">
      <dt>底模</dt>
      <dd>{{ models }}</dd>
    </template>
    <dt>画布结构</dt>
    <dd>{{ graph.nodes.length }} 个节点，{{ graph.edges.length }} 条连接</dd>
    <dt>训练目标</dt>
    <dd>{{ graph.nodes.filter((n) => n.kind === 'train').length }} 个</dd>
    <template v-if="graph.engine">
      <dt>来源引擎</dt>
      <dd>{{ graph.engine }}</dd>
    </template>
  </dl>
</template>
<style scoped>
.flow-preview {
  width: 100%;
  display: block;
  background-color: var(--panel);
  border: 1px solid var(--line);
  background-image:
    linear-gradient(var(--grid-line) 1px, transparent 1px),
    linear-gradient(90deg, var(--grid-line) 1px, transparent 1px);
  background-size: 16px 16px;
}
</style>
