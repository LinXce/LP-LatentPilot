<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, nextTick, ref, useId, watch } from 'vue'
import { Plus } from '@lucide/vue'
import { specs } from '../client'
import { readonly } from '../flow/editor'
import { purpose } from '../flow/nodeHelp'
import { classic } from '../theme'
import { color, icons } from '../flow/visual'

const props = defineProps<{ kind: string; library?: boolean; highlight?: boolean }>()
const emit = defineEmits<{ add: [kind: string] }>()
const preview = defineModel<string>({ required: true })
const info = useId()
const item = ref<HTMLElement>()
const spec = computed(() => specs.value[props.kind])
const expanded = computed(() => preview.value === props.kind)
const title = computed(() => spec.value.title)
const connections = computed(() => {
  const { inputs, outputs, module } = spec.value
  const required = inputs.filter((p) => p.required)
  const rows: { label: string; names: string[] }[] = []
  if (required.length) rows.push({ label: tx('必接'), names: required.map((p) => p.label) })
  else if (inputs.length) rows.push({ label: tx('输入'), names: inputs.map((p) => p.label) })
  if (outputs.length) rows.push({ label: tx('输出'), names: outputs.map((p) => p.label) })
  if (module && specs.value[module.host])
    rows.push({
      label: tx('接入'),
      names: (module.hosts ?? [module.host]).map((k) => specs.value[k].title),
    })
  return rows
})

function drag(e: DragEvent) {
  if (!props.library || readonly.value || !e.dataTransfer) {
    e.preventDefault()
    return
  }
  e.dataTransfer.effectAllowed = 'copy'
  e.dataTransfer.setData('lp-kind', props.kind)
}
function add(e: MouseEvent) {
  // Repeated clicks of the same mouse gesture should only insert one card.
  if (readonly.value || e.detail > 1) return
  emit('add', props.kind)
}
watch(expanded, async (show) => {
  if (show) {
    await nextTick()
    item.value?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }
})
</script>
<template>
  <div ref="item" class="entry" :class="{ highlight, expanded }" :data-kind="kind">
    <div class="node-choice">
      <button
        type="button"
        class="choice-name"
        :aria-expanded="expanded"
        :aria-controls="expanded ? info : undefined"
        :aria-describedby="expanded ? info : undefined"
        :title="library && !readonly ? tx('点击查看用途，拖到画布添加') : tx('查看节点用途和接口')"
        :draggable="library && !readonly"
        @dragstart="drag"
        @click="preview = expanded ? '' : kind"
      >
        <component
          :is="icons[kind] ?? icons.unknown"
          :size="16"
          :color="highlight ? 'currentColor' : classic ? color(kind) : 'var(--muted)'"
        />
        <span>{{ title }}</span>
      </button>
      <button
        type="button"
        class="choice-add"
        :disabled="readonly"
        :title="readonly ? tx('只读快照，无法添加节点') : tx('添加{0}', title)"
        :aria-label="tx('添加{0}', title)"
        @click="add"
      >
        <Plus :size="16" aria-hidden="true" />
      </button>
    </div>
    <div v-if="expanded" :id="info" class="node-note">
      <p>{{ purpose[kind] || title }}</p>
      <div class="ports" v-for="row in connections" :key="row.label">
        <b>{{ row.label }}</b>
        <div>
          <span v-for="(label, index) in row.names" :key="index">{{ label }}</span>
        </div>
      </div>
    </div>
  </div>
</template>
<style scoped>
.entry {
  color: var(--fg);
  font-size: 13px;
}
.node-choice {
  display: flex;
  align-items: stretch;
  border-radius: var(--radius);
  transition:
    background-color 0.14s,
    box-shadow 0.15s;
}
.node-choice button {
  background: transparent;
  color: inherit;
  padding: 0;
  border: 0;
  min-height: 34px;
  border-radius: var(--radius-sm);
}
.node-choice .choice-name {
  flex: 1;
  min-width: 0;
  padding-inline: 8px 2px;
  gap: 8px;
  justify-content: flex-start;
  text-align: left;
}
.choice-name[draggable='true'] {
  cursor: grab;
}
.choice-name[draggable='true']:active {
  cursor: grabbing;
}
.choice-name span {
  white-space: normal;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
@container node-library (max-width: 182px) {
  .node-choice .choice-name {
    gap: 5px;
    padding-inline: 5px 1px;
  }
  .choice-name span {
    font-size: 12px;
  }
}
.node-choice .choice-add {
  width: 32px;
  flex: 0 0 32px;
  color: var(--sub);
  justify-content: center;
  border-left: 1px solid transparent;
}
.node-choice:hover,
.expanded .node-choice,
.node-choice:focus-within {
  color: var(--a);
  background: var(--raised);
}
.node-choice:is(:hover, :focus-within) .choice-add,
.expanded .choice-add {
  border-left-color: var(--line);
}
.highlight .node-choice {
  background: var(--selection-bg);
  color: var(--selection-fg);
  font-weight: 600;
}
.highlight .choice-add {
  color: var(--selection-fg);
}
.node-choice .choice-add:hover:not(:disabled) {
  color: white;
  background: var(--klein);
}
.node-choice button:focus-visible {
  outline: 2px solid currentColor;
  outline-offset: -3px;
}
.node-note {
  border-radius: var(--radius);
  padding: 6px 8px 8px;
  background: var(--panel);
  color: var(--muted);
  font-size: 12px;
  line-height: 1.6;
  overflow-wrap: anywhere;
  animation: veil 0.15s ease;
}
.node-note p {
  margin: 0 0 4px;
  color: var(--fg);
}
.ports {
  display: grid;
  grid-template-columns: max-content minmax(0, 1fr);
  gap: 6px;
}
.ports span {
  display: inline-block;
  max-width: 100%;
  margin-inline-end: 7px;
  vertical-align: top;
}
.node-note b {
  color: var(--a);
  font-weight: 500;
}
:where([data-design='classic']) .highlight .node-choice {
  box-shadow: 2px 2px var(--offset);
}
:where([data-design='classic']) .highlight .choice-add {
  border-left-color: #ffffff54;
}
:where([data-design='classic']) .node-note {
  border-left: 2px solid var(--a);
}
@media (pointer: coarse) {
  .node-choice button {
    min-height: 44px;
  }
  .node-choice .choice-add {
    width: 44px;
    flex-basis: 44px;
  }
}
</style>
