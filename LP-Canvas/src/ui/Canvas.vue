<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch, defineAsyncComponent, onUnmounted } from 'vue'
import { presetRequest, setCompact } from '../flow/presetActions'
import NodeMenu from './NodeMenu.vue'
import BundleCard from './BundleCard.vue'
const PresetDialog = defineAsyncComponent(() => import('./PresetDialog.vue'))
import { Minus, Plus, Maximize, LayoutDashboard, MousePointer2, Hand, Group, Ungroup } from '@lucide/vue'
import { useStage } from '../flow/useStage'
import { provideGripZoom } from './gripZoom'
import { grid, minimap } from '../theme'
import { useCardPresentation } from './useCardPresentation'
import { active, selected, selectionEdge, view, doc, groupSelection, readonly, jump } from '../flow/editor'
import OverviewMap from './OverviewMap.vue'
import DenseCards from './DenseCards.vue'
import StageWires from './StageWires.vue'
import QuickAddMenu from './QuickAddMenu.vue'
import { bounds } from '../flow/visual'
import type { Block } from '../flow/types'
import { branchIndex } from '../flow/branches'
import { specs } from '../client'
import BlockCard from './BlockCard.vue'
import CardEditor from './CardEditor.vue'
import DatasetCover from '../library/DatasetCover.vue'
import { useDatasetHover } from '../library/datasetHover'
const props = defineProps<{ resume?: boolean }>()
const editing = ref<{ id: string; field?: string }>()
const editedNode = computed(() => editing.value && branchIndex(doc.value).byId.get(editing.value.id))
function editSettings(id: string, field?: string) {
  editing.value = { id, field }
}
watch(
  () => doc.value.id,
  () => {
    editing.value = undefined
  },
)
import BlankGraph from './BlankGraph.vue'
const {
  size,
  previewSize,
  previewRows,
  resizeRows,
  toggleFold,
  toggleDetails,
  visible,
  dense,
  rasterItems,
  visibleBundles,
  items,
  moving,
  wires,
  compact,
  trace,
  pin,
  sharedInputs,
  popup,
  tool,
  transform,
  interacting,
  zooming,
  fitAll,
  zoomAt,
  actualSize,
  wheel,
  place,
  menu,
  start,
  move,
  end,
  lost,
  cancel,
  arrange,
  box,
  local,
} = useStage(props.resume)
const selectedIds = computed(() => new Set(selected.value))
const wireTypes = computed(() => {
  const start = pin.value
  if (!start) return
  if (start.side === 'out') return { side: 'in', types: [start.id] }
  const source = branchIndex(doc.value).byId.get(start.node)
  const input = source && specs.value[source.kind]?.inputs.find((s) => s.id === start.id)
  return { side: 'out', types: input?.types ?? [] }
})
const clusters = computed(() => {
  const map = new Map<string, Block[]>()
  for (const n of items.value)
    if (n.group) {
      if (!map.has(n.group)) map.set(n.group, [])
      map.get(n.group)!.push(n)
    }
  return [...map].map(([key, nodes]) => ({
    key,
    ...bounds(nodes),
    count: nodes.length,
    name:
      nodes.length > 1 && nodes.every((n) => n.bundle && !n.bundle.compact)
        ? nodes[0].bundle?.name
        : undefined,
  }))
})
const grouped = computed(() => doc.value.nodes.some((n) => n.group && selectedIds.value.has(n.id)))
const nodeMenu = ref<{ x: number; y: number }>()
const {
  preview: cover,
  enter: hoverDataset,
  leave: leaveDataset,
  hide: hideCover,
} = useDatasetHover(
  () =>
    !!(
      moving.value.size ||
      pin.value ||
      box.value ||
      popup.value ||
      nodeMenu.value ||
      editing.value ||
      zooming.value
    ),
)
watch(size, hideCover)
function contextMenu(e: MouseEvent) {
  const el = e.target as Element
  if (readonly.value || el.closest('input,textarea,select,.port-menu,.hud')) return
  const node = el.closest<HTMLElement>('[data-node]')?.dataset.node
  const group = el.closest<HTMLElement>('[data-cluster]')?.dataset.cluster
  if (!node && !group) {
    menu(local(e))
    return
  }
  cancel()
  selectionEdge.value = ''
  if (group) selected.value = doc.value.nodes.filter((n) => n.group === group).map((n) => n.id)
  else if (node && !selected.value.includes(node)) selected.value = [node]
  nodeMenu.value = { x: e.clientX, y: e.clientY }
}
function dismissPresets() {
  nodeMenu.value = undefined
  presetRequest.value = undefined
}
watch(() => doc.value.id, dismissPresets)
onUnmounted(dismissPresets)
const participants = computed(() => {
  const set = new Set(active.value)
  for (const edge of branchIndex(doc.value).outgoing.get(doc.value.target) ?? []) set.add(edge.target)
  for (const n of doc.value.nodes)
    if (
      n.kind === 'preview' &&
      branchIndex(doc.value)
        .incoming.get(n.id)
        ?.some((e) => set.has(e.source))
    )
      set.add(n.id)
  return set
})
const { summary, animateCards } = useCardPresentation({
  visible,
  compact,
  dense,
  selected: selectedIds,
  view,
  size,
})
provideGripZoom(() => view.value.zoom)
function dropNode(e: DragEvent) {
  const kind = e.dataTransfer?.getData('lp-kind')
  if (kind && !readonly.value && Object.hasOwn(specs.value, kind)) place(kind, local(e))
}
function doubleClick(e: MouseEvent) {
  const hit = document.elementFromPoint(e.clientX, e.clientY)
  if (!hit || hit.closest('button,input,select,.nodrag,.hud,.port-menu')) return
  const n = hit.closest<HTMLElement>('[data-node]')?.dataset.node
  if (n) {
    e.stopPropagation()
    jump(n)
  } else if (hit === e.currentTarget) menu(local(e))
}
const background = computed(() => {
  if (!grid.value) return { backgroundImage: 'none' }
  const { x, y, zoom } = view.value
  const spacing = 24 * zoom * (zoom < 0.24 ? 4 : zoom < 0.55 ? 2 : 1)
  return {
    backgroundPosition: x + 'px ' + y + 'px',
    backgroundSize: spacing + 'px ' + spacing + 'px',
  }
})
defineExpose({ place, menu, cancel, fitAll, arrange, interacting })
</script>
<template>
  <div
    class="stage"
    ref="stage"
    tabindex="0"
    :class="{ linking: !!pin, selecting: tool === 'select', interacting, 'animate-cards': animateCards }"
    :aria-label="tx('工作流画布')"
    :style="background"
    @pointerover="hoverDataset"
    @pointerout="leaveDataset"
    @pointerdown.capture="hideCover"
    @pointercancel.capture="hideCover"
    @wheel.capture.passive="hideCover"
    @wheel="wheel"
    @pointerdown="start"
    @pointermove="move"
    @pointerup="end"
    @lostpointercapture="lost"
    @pointercancel="cancel"
    @dblclick.capture="doubleClick"
    @contextmenu.prevent="contextMenu"
    @dragover.prevent
    @drop.prevent="dropNode"
  >
    <div class="surface" :class="{ zooming }" :style="{ transform }">
      <div
        v-for="(g, i) in clusters"
        :key="g.key"
        class="cluster"
        :style="{
          left: g.x - 20 + 'px',
          top: g.y - 48 + 'px',
          width: g.w + 40 + 'px',
          height: g.h + 70 + 'px',
        }"
      >
        <button :data-cluster="g.key" :title="tx('拖动分组')">
          {{ g.name || tx('分组 {0}', i + 1) }} · {{ g.count }}
        </button>
        <button
          v-if="g.name && !readonly"
          style="left: auto; right: 8px; color: var(--a)"
          @click="setCompact(g.key, true)"
        >
          {{ tx('收起子工作流') }}
        </button>
      </div>
      <StageWires
        :wires="wires"
        :selected="selectionEdge"
        :participants="participants"
        :has-target="!!doc.target"
        :trace="trace"
      />
      <DenseCards
        v-if="dense"
        :visible="visible"
        :raster-items="rasterItems"
        :zooming="zooming"
        :moving="moving"
        :picked="selectedIds"
        :participants="participants"
        :shared-inputs="sharedInputs"
        :size="size"
      />
      <BlockCard
        v-else
        v-for="n in visible"
        :key="n.id"
        v-memo="[
          n,
          selectedIds.has(n.id),
          participants.has(n.id),
          !!doc.target,
          summary(n.id),
          animateCards,
          wireTypes,
          sharedInputs.get(n.id),
        ]"
        :n="n"
        :chosen="selectedIds.has(n.id)"
        :active="participants.has(n.id)"
        :class="{ dim: doc.target && !participants.has(n.id) }"
        :compact="summary(n.id)"
        resizable
        :animate="animateCards"
        @edit-settings="editSettings"
        @preview-size="previewSize"
        @preview-rows="previewRows"
        @resize-rows="resizeRows"
        @toggle-fold="toggleFold"
        @toggle-details="toggleDetails"
        :wire-types="wireTypes"
        :shared-input="sharedInputs.get(n.id)"
      />
      <BundleCard
        v-for="{ group, proxy } in visibleBundles"
        :key="group.group"
        :bundle="group"
        :proxy="proxy"
        :chosen="group.nodes.some((n) => selectedIds.has(n.id))"
        :compact="compact"
        @edit-settings="editSettings"
      />
    </div>
    <div
      v-if="box"
      class="marquee"
      :style="{ left: box.x + 'px', top: box.y + 'px', width: box.w + 'px', height: box.h + 'px' }"
    ></div>
    <BlankGraph v-if="!items.length" @add="menu()" />
    <DatasetCover v-if="cover" v-bind="cover" />
    <div class="hud tools">
      <button
        :aria-label="tx('平移')"
        :title="tx('平移')"
        :aria-pressed="tool === 'pan'"
        :class="{ picked: tool === 'pan' }"
        @click="tool = 'pan'"
      >
        <Hand />
      </button>
      <button
        :aria-label="tx('框选')"
        :title="tx('框选 (Shift)')"
        :aria-pressed="tool === 'select'"
        :class="{ picked: tool === 'select' }"
        @click="tool = 'select'"
      >
        <MousePointer2 />
      </button>
      <i />
      <button :aria-label="tx('缩小')" @click="zoomAt(0.83)"><Minus /></button>
      <button :title="tx('恢复 100%')" @click="actualSize">{{ Math.round(view.zoom * 100) }}%</button>
      <button :aria-label="tx('放大')" @click="zoomAt(1.2)"><Plus /></button>
      <i />
      <button :title="tx('适应视图 (F)')" @click="fitAll"><Maximize /></button>
      <button
        v-if="selected.length > 1 && !readonly"
        :title="tx('组成分组 (Ctrl G)')"
        @click="groupSelection()"
      >
        <Group />
      </button>
      <button
        v-if="grouped && !readonly"
        :title="tx('取消分组 (Ctrl Shift G)')"
        @click="groupSelection(true)"
      >
        <Ungroup />
      </button>
      <button :disabled="readonly" :title="tx('自动排布')" @click="arrange"><LayoutDashboard /></button>
    </div>
    <OverviewMap v-if="minimap && items.length" :items="items" :picked="selectedIds" :size="size" />
    <QuickAddMenu v-if="popup" :popup="popup" @close="cancel" @add="place" />
  </div>
  <NodeMenu v-if="nodeMenu" :x="nodeMenu.x" :y="nodeMenu.y" @close="nodeMenu = undefined" />
  <PresetDialog v-if="presetRequest" :request="presetRequest" @close="presetRequest = undefined" />
  <CardEditor
    v-if="editedNode"
    :key="editedNode.id"
    :node="editedNode"
    :field="editing?.field"
    @open="editSettings"
    @close="editing = undefined"
  />
</template>
