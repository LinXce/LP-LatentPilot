<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref, computed, onMounted, onBeforeUnmount, nextTick } from 'vue'
import { BookmarkPlus, Blocks, BookOpen, Expand, Shrink, Ungroup, SlidersHorizontal } from '@lucide/vue'
import { canUsePresets, openPresets, setCompact } from '../flow/presetActions'
import { doc, groupSelection, selected } from '../flow/editor'
import { dismissOutside } from './menuDismiss'
const props = defineProps<{ x: number; y: number }>()
const emit = defineEmits<{ close: [] }>()
const menu = ref<HTMLElement>()
const at = ref({ left: props.x + 'px', top: props.y + 'px' })
const nodes = computed(() => {
  const ids = new Set(selected.value)
  return doc.value.nodes.filter((n) => ids.has(n.id))
})
const bundle = computed(() => {
  const first = nodes.value[0]
  if (!first?.bundle || !first.group) return
  const all = doc.value.nodes.filter((n) => n.group === first.group)
  if (all.length !== nodes.value.length || all.some((n) => !n.bundle || !selected.value.includes(n.id)))
    return
  return { group: first.group, ...first.bundle }
})
function navigate(e: KeyboardEvent) {
  if (e.key === 'Escape') return emit('close')
  if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return
  e.preventDefault()
  const list = [...menu.value!.querySelectorAll('button:not(:disabled)')] as HTMLButtonElement[]
  const i = list.findIndex((b) => b === document.activeElement)
  list[
    e.key === 'Home'
      ? 0
      : e.key === 'End'
        ? list.length - 1
        : (i + (e.key === 'ArrowDown' ? 1 : list.length - 1)) % list.length
  ]?.focus()
}
let remove: undefined | (() => void)
onMounted(async () => {
  await nextTick()
  if (!menu.value) return
  const r = menu.value.getBoundingClientRect()
  at.value = {
    left: Math.max(4, Math.min(props.x, innerWidth - r.width - 6)) + 'px',
    top: Math.max(4, Math.min(props.y, innerHeight - r.height - 6)) + 'px',
  }
  remove = dismissOutside(menu, () => emit('close'))
  menu.value.querySelector<HTMLButtonElement>('button:not(:disabled)')?.focus()
})
onBeforeUnmount(() => remove?.())
</script>
<template>
  <Teleport to="body">
    <div
      ref="menu"
      class="node-context pop"
      role="menu"
      :aria-label="tx('节点操作')"
      :style="at"
      @contextmenu.prevent
      @keydown.stop="navigate"
      @click="emit('close')"
    >
      <button v-if="bundle" role="menuitem" @click="setCompact(bundle.group, !bundle.compact)">
        <component :is="bundle.compact ? Expand : Shrink" />
        {{ bundle.compact ? tx('展开子工作流') : tx('收起子工作流') }}
      </button>
      <button v-if="nodes.length > 1" role="menuitem" @click="openPresets('wrap')">
        <component :is="bundle ? SlidersHorizontal : Blocks" />
        {{ bundle ? tx('编辑子工作流') : tx('封装为子工作流') }}
      </button>
      <button role="menuitem" :disabled="!canUsePresets" @click="openPresets('save')">
        <BookmarkPlus />
        {{ tx('保存为预设') }}
      </button>
      <button
        role="menuitem"
        v-if="nodes.length === 1"
        :disabled="!canUsePresets"
        @click="openPresets('apply')"
      >
        <BookOpen />
        {{ tx('应用预设') }}
      </button>
      <button v-if="bundle" role="menuitem" @click="groupSelection(true)">
        <Ungroup />
        {{ tx('解除封装') }}
      </button>
      <small v-if="!canUsePresets">{{ tx('连接支持预设的本地服务后可用') }}</small>
    </div>
  </Teleport>
</template>
<style scoped>
.node-context {
  position: fixed;
  z-index: 1100;
  width: min(198px, 100vw - 12px);
  max-height: calc(100vh - 10px);
  overscroll-behavior: contain;
  padding: 5px;
}
.node-context button {
  width: 100%;
  display: grid;
  grid-template-columns: 16px minmax(0, 1fr);
  justify-content: start;
  text-align: left;
  align-items: center;
  gap: 9px;
  min-height: 35px;
  white-space: normal;
  font-size: 13px;
  color: var(--fg);
  padding: 6px 9px;
}
.node-context button:is(:focus-visible, :enabled:hover) {
  outline-offset: -2px;
  color: var(--a);
  background: var(--raised);
}
.node-context svg {
  width: 16px;
  height: 16px;
  color: var(--a);
}
.node-context small {
  display: block;
  padding: 4px 10px;
  color: var(--muted);
}
</style>
