<script setup lang="ts" generic="K extends string">
import type { Component } from 'vue'

const choice = defineModel<K>({ required: true })
const props = defineProps<{
  id: string
  label: string
  disabled?: boolean
  items: readonly { id: K; label: string; icon: Component }[]
}>()
function move(e: KeyboardEvent, index: number) {
  const count = props.items.length
  let next: number
  switch (e.key) {
    case 'ArrowRight':
      next = (index + 1) % count
      break
    case 'ArrowLeft':
      next = (index + count - 1) % count
      break
    case 'Home':
      next = 0
      break
    case 'End':
      next = count - 1
      break
    default:
      return
  }
  e.preventDefault()
  choice.value = props.items[next].id
  const tabs = (e.currentTarget as HTMLElement).parentElement
  tabs?.querySelectorAll('button')[next]?.focus()
}
</script>
<template>
  <div role="tablist" class="menu-tabs" :aria-label="label">
    <button
      v-for="(item, index) in items"
      :key="item.id"
      :id="id + '-' + item.id"
      role="tab"
      :aria-selected="choice === item.id"
      :disabled="disabled"
      :aria-controls="id + '-panel'"
      :tabindex="choice === item.id ? 0 : -1"
      @click="choice = item.id"
      @keydown="move($event, index)"
    >
      <component :is="item.icon" :size="15" />
      {{ item.label }}
    </button>
  </div>
</template>
<style scoped>
.menu-tabs {
  display: flex;
  color: var(--muted);
  box-shadow: inset 0 -1px var(--line);
  font-size: 13px;
}
.menu-tabs button {
  min-height: 40px;
  border-radius: var(--radius) var(--radius) 0 0;
  padding-inline: 12px;
  border-bottom-width: 2px;
}
.menu-tabs button:focus-visible {
  outline-offset: -3px;
}
.menu-tabs [aria-selected='true'] {
  color: var(--a);
  border-bottom-color: currentColor;
  font-weight: 650;
}
@media (max-width: 480px) {
  .menu-tabs button {
    padding-inline: 6px;
    flex: 1;
  }
}
@media (max-width: 370px) {
  .menu-tabs button svg {
    display: none;
  }
}
</style>
