<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { Blocks, Expand, SlidersHorizontal } from '@lucide/vue'
import { color, height, width } from '../flow/visual'
import { item as cardProperty } from '../flow/cardProperties'
import { specs } from '../client'
import { readonly, selected, selectionEdge } from '../flow/editor'
import { openPresets, pinnedRows, setCompact } from '../flow/presetActions'
import { bundleLimit, bundleRow, type Bundle } from '../flow/subflows'
import { startField } from '../flow/startMode'
import type { Block } from '../flow/types'
import InlineField from './InlineField.vue'

const props = defineProps<{ bundle: Bundle; proxy: Block; compact: boolean; chosen: boolean }>()
const emit = defineEmits<{ editSettings: [id: string, field: string] }>()
const rows = computed(() =>
  props.compact
    ? []
    : props.bundle.nodes.flatMap((node) =>
        pinnedRows(node).map((row) => ({ node, row, info: cardProperty(node, row.key, row.f, row.value) })),
      ),
)
const titles = computed(
  () => new Map(props.bundle.nodes.map((n) => [n.id, n.label || specs.value[n.kind]?.title || n.kind])),
)
const visibleRows = computed(() => Math.min(bundleLimit, props.bundle.rowCount))
const scrollable = computed(
  () =>
    rows.value.length +
      rows.value.filter(({ row }) => startField(row.key)).length +
      Number(rows.value.length < props.bundle.fieldCount) >
    visibleRows.value,
)
function selectGroup(e: Event) {
  if (!(e.target as Element).closest('.card-setting')) return
  selectionEdge.value = ''
  selected.value = props.bundle.nodes.map((n) => n.id)
}
</script>
<template>
  <article
    class="block bundle"
    :data-cluster="bundle.group"
    :class="{ chosen, compact }"
    :aria-label="tx('子工作流 {0}', bundle.name)"
    :style="{
      left: proxy.x + 'px',
      top: proxy.y + 'px',
      width: width(proxy) + 'px',
      height: height(proxy) + 'px',
      '--tint': 'var(--a)',
      '--summary-shift': (height(proxy) - 48) / 2 + 'px',
    }"
    @click="selectGroup"
  >
    <header>
      <Blocks :size="18" />
      <strong :title="bundle.name">{{ bundle.name }}</strong>
      <small v-if="!compact">{{ tx('{0} 节点', bundle.nodes.length) }}</small>
      <button
        v-if="!readonly && !compact"
        :title="tx('展开子工作流')"
        :aria-label="tx('展开子工作流')"
        @click="setCompact(bundle.group, false)"
      >
        <Expand :size="16" />
      </button>
    </header>
    <button
      v-for="p in [...bundle.inputs, ...bundle.outputs]"
      :key="p.node + p.side + p.id"
      class="pin"
      :class="[p.side, { plugged: p.connected }]"
      :data-pin="p.id"
      :data-owner="p.node"
      :data-side="p.side"
      :style="{ top: p.y - 1 + 'px', '--wire': color(p.id) }"
      :title="titles.get(p.node) + ' · ' + p.label"
      :aria-label="bundle.name + ' ' + p.label + (p.side === 'in' ? tx(' 输入') : tx(' 输出'))"
    >
      <span v-if="!compact">
        {{ p.label }}
        <b v-if="p.side === 'in' && p.socket.required">*</b>
      </span>
    </button>
    <div
      v-if="!compact && bundle.fieldCount"
      class="inline-extras nodrag"
      :class="{ scrollable }"
      :style="{
        top: bundle.bodyTop + 'px',
        height: visibleRows * bundleRow - 4 + 'px',
      }"
      @wheel="scrollable && !$event.ctrlKey && $event.stopPropagation()"
    >
      <div
        v-for="{ node, row, info } in rows"
        :key="node.id + row.key"
        class="bundle-field"
        :class="{ disabled: !row.allowed, 'start-field': startField(row.key) }"
        :inert="!row.allowed"
      >
        <InlineField
          :host="node"
          :node="node"
          :field="row.f"
          :name="row.key"
          :value="row.value"
          :hint="info.hint"
          :summary="info.summary"
          :interval="row.interval"
          :placeholder="row.placeholder"
          @open="emit('editSettings', node.id, row.key)"
        />
      </div>
      <small v-if="rows.length < bundle.fieldCount" class="unavailable">
        {{ tx('部分参数由连线或当前模式控制') }}
      </small>
    </div>
    <button
      v-if="!readonly && !compact"
      class="customize"
      :title="tx('选择子工作流显示的参数')"
      @click="
        openPresets(
          'wrap',
          bundle.nodes.map((n) => n.id),
        )
      "
    >
      <SlidersHorizontal :size="13" />
      {{ tx('常用参数 · {0}', rows.length) }}
    </button>
  </article>
</template>
<style scoped>
.bundle > header small {
  flex: none;
  font-size: 12px;
  margin-inline: 3px;
}
.bundle .pin span {
  max-width: 129px;
  overflow: hidden;
  text-overflow: ellipsis;
}
.bundle .customize {
  position: absolute;
  inset: auto 12px 5px;
  display: flex;
  gap: 6px;
  justify-content: center;
  align-items: center;
  height: 26px;
  color: var(--a);
  border: 1px solid var(--line);
  font-size: 12px;
}
.bundle-field.disabled {
  opacity: 0.6;
}
.bundle-field {
  height: 32px;
  min-width: 0;
  scroll-snap-align: start;
}
.bundle-field.start-field {
  grid-row: span 2;
  height: auto;
}
.bundle-field :deep(.start-mode) {
  height: 32px;
}
.unavailable {
  color: var(--muted);
  align-self: center;
}
</style>
