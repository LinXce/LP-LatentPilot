<script setup lang="ts">
import { computed, ref, watchPostEffect } from 'vue'
import { offline, modelKey } from '../flow/catalog'
import { canvasPalette } from '../ui/canvasPalette'
import { branchIndex } from '../flow/branches'
import { bounds, width, height, color, pinAt, curve } from '../flow/visual'
import { display } from '../flow/labels'
import type { Workflow } from '../flow/types'
const props = defineProps<{ graph: Workflow; label?: string; showParts?: boolean }>()
const parts = computed(() => {
  const names = new Map<string, number>()
  for (const n of props.graph.nodes) {
    const title = offline.capabilities.nodes[n.kind]?.title || n.kind
    names.set(title, (names.get(title) ?? 0) + 1)
  }
  return [...names].map(([title, count]) => title + (count > 1 ? ' × ' + count : '')).join('、')
})
const captions: Record<string, string> = {
  model: '底模',
  adapter: '微调',
  output: '输出',
  train: '训练',
  preview: '预览',
  runtime: '运行',
  sample: '采样',
  state: '续训',
  new_lora: 'LoRA',
  weights: '权重',
}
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
  const ink = canvasPalette.value
  ctx.globalAlpha = 1
  for (const n of w.nodes) {
    const target = w.target === n.id
    if (ink.classic) {
      ctx.fillStyle = target ? ink.active : color(n.kind)
      ctx.globalAlpha = target ? 1 : 0.22
      ctx.fillRect(n.x, n.y, width(n), height(n))
      ctx.globalAlpha = 1
      ctx.fillRect(n.x, n.y, width(n), Math.min(26, height(n)))
    } else {
      ctx.beginPath()
      ctx.roundRect(n.x, n.y, width(n), height(n), 16)
      ctx.fillStyle = target ? ink.active : ink.surface
      ctx.fill()
      ctx.strokeStyle = target ? ink.accent : ink.border
      ctx.lineWidth = (target ? 3 : 1.5) / s
      ctx.stroke()
      ctx.beginPath()
      ctx.roundRect(n.x + 14, n.y + 14, Math.min(58, width(n) * 0.28), 8, 4)
      ctx.fillStyle = color(n.kind)
      ctx.fill()
    }
    // Keep the thumbnail legible without creating one DOM element per node.
    if (props.showParts && width(n) * s >= 76 && height(n) * s >= 53) {
      const text = captions[n.kind] ?? offline.capabilities.nodes[n.kind]?.title
      if (!text || (text.length > 4 && n.kind !== 'dataset')) continue
      ctx.save()
      ctx.translate(n.x + width(n) / 2, n.y + (height(n) + 26) / 2)
      ctx.scale(1 / s, 1 / s)
      ctx.fillStyle = target ? ink.selectedText : ink.text
      ctx.font = '600 23px ' + ink.font
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      ctx.fillText(text, 0, 0, width(n) * s - 12)
      ctx.restore()
    }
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
    :aria-label="label || '已保存工作流的节点与连线'"
  />
  <p v-else>空白工作流</p>
  <dl class="record-fields">
    <template v-if="models">
      <dt>底模</dt>
      <dd>{{ models }}</dd>
    </template>
    <dt>画布结构</dt>
    <dd>
      <details v-if="showParts" class="preview-parts">
        <summary>{{ graph.nodes.length }} 个节点，{{ graph.edges.length }} 条连接</summary>
        <p>{{ parts }}</p>
      </details>
      <template v-else>{{ graph.nodes.length }} 个节点，{{ graph.edges.length }} 条连接</template>
    </dd>
    <dt>训练目标</dt>
    <dd
      v-if="
        showParts &&
        !graph.nodes.some((n) => n.kind === 'train') &&
        graph.nodes.some((n) => n.kind === 'preview')
      "
    >
      仅预览数据，不提交训练
    </dd>
    <dd v-else>{{ graph.nodes.filter((n) => n.kind === 'train').length }} 个</dd>
    <template v-if="graph.engine">
      <dt>来源引擎</dt>
      <dd>{{ graph.engine }}</dd>
    </template>
  </dl>
</template>
<style scoped>
.preview-parts summary {
  color: var(--a);
  cursor: pointer;
}
.preview-parts p {
  color: var(--muted);
  font-size: 12px;
  line-height: 1.65;
  white-space: normal;
  overflow-wrap: anywhere;
  margin: 5px 0 0;
}
.flow-preview {
  color: var(--fg);
  width: 100%;
  display: block;
  background-color: var(--bg);
  border-radius: var(--radius-menu);
  background-image: var(--grid);
  background-size: 16px 16px;
}
:where([data-design='classic']) .flow-preview {
  background-color: var(--panel);
  border: 1px solid var(--line);
}
</style>
