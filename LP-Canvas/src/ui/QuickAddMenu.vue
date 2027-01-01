<script setup lang="ts">
import { computed, nextTick, ref, useTemplateRef, watch } from 'vue'
import { Search } from '@lucide/vue'
import { tx } from '../i18n/core.ts'
import { specs } from '../client'
import { doc } from '../flow/editor'
import { branchIndex } from '../flow/branches'
import { newBlock, valueInputIssue } from '../flow/graph'
import type { AddMenu } from '../flow/useStage'
import { dismissOutside } from './menuDismiss'
import { useFindShortcut } from './useFindShortcut'
import { nodeSections, useNodeBrowse } from './nodeBrowse'
import NodeChoice from './NodeChoice.vue'

const props = defineProps<{ popup: AddMenu }>()
const emit = defineEmits<{ close: []; add: [kind: string] }>()
const root = useTemplateRef<HTMLElement>('popover')
const query = useTemplateRef<HTMLInputElement>('query')
const needle = ref('')
useFindShortcut(query)
async function dismiss() {
  const stage = root.value?.parentElement
  emit('close')
  await nextTick()
  if (document.activeElement === document.body) stage?.focus({ preventScroll: true })
}
const { preview, browse } = useNodeBrowse(needle, dismiss)
watch(
  () => props.popup,
  async (_, __, cleanup) => {
    preview.value = ''
    needle.value = ''
    cleanup(dismissOutside(root, () => emit('close')))
    await nextTick()
    query.value?.focus({ preventScroll: true })
  },
  { immediate: true },
)

// Compatibility depends on the draft and port, not the text being typed.
// Keep typed-value validation out of both the canvas render and the search loop.
const candidates = computed(() => {
  const from = props.popup.origin
  const kinds = Object.keys(specs.value)
  if (!from) return kinds
  const source = branchIndex(doc.value).byId.get(from.node)
  if (!source) return []
  if (from.side === 'in') {
    const types = specs.value[source.kind]?.inputs.find((i) => i.id === from.id)?.types ?? []
    return kinds.filter((k) => specs.value[k].outputs.some((o) => types.includes(o.id)))
  }
  return kinds.filter((k) => {
    if (!specs.value[k].inputs.some((i) => i.types.includes(from.id))) return false
    return (
      from.id !== 'value' || !valueInputIssue(doc.value, source, newBlock(k, 0, 0, {}, ''), specs.value)
    )
  })
})
const options = computed(() => nodeSections(needle.value, candidates.value))
</script>

<template>
  <div
    ref="popover"
    class="port-menu pop"
    tabindex="-1"
    role="group"
    data-find-scope
    :aria-label="tx('添加节点')"
    :style="{
      '--picker-x': popup.client.x + 'px',
      '--picker-y': popup.client.y + 'px',
    }"
    @keydown="browse"
    @contextmenu.stop.prevent
  >
    <label class="filter">
      <Search :size="15" />
      <input
        ref="query"
        v-model="needle"
        aria-keyshortcuts="Control+f Meta+f"
        :placeholder="tx('搜索兼容节点')"
        :aria-label="tx('搜索兼容节点')"
      />
    </label>
    <div class="node-results scroll">
      <section v-for="section in options" :key="section.name">
        <h4 v-if="options.length > 1">
          {{ tx(section.name) }}
          <small>{{ section.kinds.length }}</small>
        </h4>
        <NodeChoice
          v-for="k in section.kinds"
          :kind="k"
          :key="k"
          :expanded="preview === k"
          @preview="preview = $event"
          @add="emit('add', k)"
        />
      </section>
      <p v-if="!options.length" role="status">{{ tx('没有匹配的节点') }}</p>
    </div>
  </div>
</template>
