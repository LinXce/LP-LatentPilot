<script setup lang="ts">
import { tx, messageMap, uiLocale } from '../i18n/core.ts'
import { computed, ref, watchPostEffect } from 'vue'
import { offline, modelKey } from '../flow/catalog'
import { canvasPalette } from '../ui/canvasPalette'
import { branchIndex } from '../flow/branches'
import { bounds, width, height, color, pinAt, curve } from '../flow/visual'
import { display } from '../flow/labels'
import type { Workflow } from '../flow/types'
const props = defineProps<{ graph: Workflow; label?: string; showParts?: boolean; compact?: boolean }>()
const parts = computed(() => {
  const names = new Map<string, number>()
  for (const n of props.graph.nodes) {
    const title = tx(offline.capabilities.nodes[n.kind]?.title ?? n.kind)
    names.set(title, (names.get(title) ?? 0) + 1)
  }
  return [...names].map(([title, count]) => title + (count > 1 ? ' × ' + count : '')).join(tx('、'))
})
const captions: Record<string, string> = messageMap({
  model: '底模',
  adapter: '微调',
  output: '输出',
  train: '训练',
  preview: '预览',
  runtime: '训练加速',
  optimizer: '优化器',
  slider: '滑块方向',
  subset: '数据集',
  layers: '训练层',
  batch: '批次',
  prompts: '提示词',
  checkpoint: '续训保存',
  sample: '采样',
  state: '续训',
  new_lora: 'LoRA',
  weights: '权重',
})
const shortEnglish: Record<string, string> = {
  dataset: 'Process',
  subset: 'Dataset',
  runtime: 'Compute',
  slider: 'Slider',
  train: 'Train',
  checkpoint: 'Resume',
  state: 'State',
  optimizer: 'Optim.',
  adapter: 'Tune',
}
const preview = ref<HTMLCanvasElement>()
const models = computed(() =>
  [
    ...new Set(
      props.graph.nodes
        .filter((n) => n.kind === 'model')
        .map((n) => display(n.params[modelKey] ?? 'moss_image_base')),
    ),
  ].join(tx('、')),
)
// Render the saved graph, never touching the live viewport. One canvas also
// keeps a large workflow from adding thousands of controls to the dialog.
watchPostEffect(() => {
  const el = preview.value,
    ctx = el?.getContext('2d')
  if (!el || !ctx) return
  // The starter layout reserves the expanded size of folded inputs. Draw those
  // labels too, without unfolding the actual workflow or any saved previews.
  const graph = props.graph
  const w =
    props.compact && graph.nodes.some((n) => n.folded)
      ? { ...graph, nodes: graph.nodes.map((n) => (n.folded ? { ...n, folded: false } : n)) }
      : graph
  const b = bounds(w.nodes)
  const sx = (el.width - 90) / b.w
  const s = Math.min(sx, (el.height - (props.compact ? 40 : 72)) / b.h)
  // Starter diagrams have four columns. Use the full width for their labels
  // while keeping the original viewport and node geometry for saved workflows.
  const scaleX = props.compact ? sx : s
  const nodes = branchIndex(w).byId
  ctx.resetTransform()
  ctx.clearRect(0, 0, el.width, el.height)
  ctx.setTransform(
    scaleX,
    0,
    0,
    s,
    el.width / 2 - (b.x + b.w / 2) * scaleX,
    el.height / 2 - (b.y + b.h / 2) * s,
  )
  ctx.lineWidth = 2.5 / Math.sqrt(s * scaleX)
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
    if (props.showParts && width(n) * scaleX >= 76 && height(n) * s >= (props.compact ? 32 : 53)) {
      const en = uiLocale() === 'en-US'
      const text =
        (en && shortEnglish[n.kind]) ||
        captions[n.kind] ||
        tx(offline.capabilities.nodes[n.kind]?.title ?? '')
      if (!text || (text.length > (en ? 10 : 4) && n.kind !== 'dataset')) continue
      ctx.save()
      ctx.translate(n.x + width(n) / 2, n.y + (height(n) + 26) / 2)
      ctx.scale(1 / scaleX, 1 / s)
      ctx.fillStyle = target ? ink.selectedText : ink.text
      ctx.font = '600 23px ' + ink.font
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      ctx.fillText(text, 0, 0, width(n) * scaleX - 12)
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
    :height="compact ? 274 : 380"
    :aria-label="label || tx('已保存工作流的节点与连线')"
  />
  <p v-else>{{ tx('空白工作流') }}</p>
  <dl class="record-fields">
    <template v-if="models && !compact">
      <dt>{{ tx('底模') }}</dt>
      <dd>{{ models }}</dd>
    </template>
    <dt>{{ tx('画布结构') }}</dt>
    <dd>
      <details v-if="showParts" class="preview-parts">
        <summary>{{ tx('{0} 个节点，{1} 条连接', graph.nodes.length, graph.edges.length) }}</summary>
        <p>{{ parts }}</p>
      </details>
      <template v-else>{{ tx('{0} 个节点，{1} 条连接', graph.nodes.length, graph.edges.length) }}</template>
    </dd>
    <template v-if="!compact">
      <dt>{{ tx('训练目标') }}</dt>
      <dd
        v-if="
          showParts &&
          !graph.nodes.some((n) => n.kind === 'train') &&
          graph.nodes.some((n) => n.kind === 'preview')
        "
      >
        {{ tx('仅预览数据，不提交训练') }}
      </dd>
      <dd v-else>{{ tx('{0} 个', graph.nodes.filter((n) => n.kind === 'train').length) }}</dd>
    </template>
    <template v-if="graph.engine">
      <dt>{{ tx('来源引擎') }}</dt>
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
