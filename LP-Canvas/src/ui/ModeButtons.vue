<script setup lang="ts" generic="T extends string">
defineProps<{
  title: string
  active: T
  choices: ReadonlyArray<{ key: T; label: string; name?: string; hint?: string; disabled?: boolean }>
  disabled?: boolean
  compact?: boolean
}>()
defineEmits<{ choose: [key: T] }>()
function moveChoice(e: KeyboardEvent) {
  if (
    e.isComposing ||
    e.altKey ||
    e.ctrlKey ||
    e.metaKey ||
    e.shiftKey ||
    !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)
  )
    return
  const keys = Array.from(
    (e.currentTarget as HTMLElement).querySelectorAll<HTMLButtonElement>('button:enabled'),
  )
  const at = keys.indexOf(e.target as HTMLButtonElement)
  if (at < 0) return
  e.preventDefault()
  e.stopPropagation()
  const index =
    e.key === 'Home' ? 0 : e.key === 'End' ? keys.length - 1 : at + (e.key === 'ArrowLeft' ? -1 : 1)
  const next = keys[index]
  if (!next || next === e.target) return
  next.focus({ preventScroll: true })
  next.click()
}
</script>
<template>
  <div class="parameter-mode" :class="{ compact }" role="group" :aria-label="title" @keydown="moveChoice">
    <button
      v-for="choice in choices"
      :key="choice.key"
      :value="choice.key"
      type="button"
      :disabled="disabled || choice.disabled"
      :aria-label="choice.name ?? choice.label"
      :aria-pressed="active === choice.key"
      :title="choice.hint"
      @click="$emit('choose', choice.key)"
    >
      {{ choice.label }}
    </button>
  </div>
</template>
<style scoped>
.parameter-mode {
  flex: none;
  display: inline-flex;
  align-items: stretch;
  border: 2px solid transparent;
  background: var(--raised);
  border-radius: var(--radius);
}
.parameter-mode button {
  gap: 5px;
  min-height: 32px;
  padding: 0 10px;
  font-size: 13px;
  font-weight: 500;
  border-radius: var(--radius-sm);
  color: var(--muted);
  border: 0;
}
.parameter-mode button::before {
  content: '';
  box-sizing: border-box;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  border: 1px solid currentColor;
  color: var(--muted);
  transition: transform var(--press);
}
.parameter-mode button:active:enabled::before {
  transform: scale(0.8);
}
.parameter-mode button[aria-pressed='false']:enabled:hover {
  color: var(--a);
  background: var(--panel);
}
.parameter-mode button:focus-visible {
  position: relative;
  outline-offset: 1px;
  box-shadow: 0 0 0 1px var(--surface);
}
.parameter-mode button[aria-pressed='true'] {
  background: var(--surface);
  color: var(--a);
  font-weight: 600;
  box-shadow: 0 1px 3px var(--offset);
}
.parameter-mode button[aria-pressed='true']::before {
  color: inherit;
  background: radial-gradient(circle, currentColor 38%, transparent 45%);
}
.parameter-mode.compact {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
}
.parameter-mode.compact button {
  border-radius: var(--radius-xs);
  min-height: 22px;
  gap: 2px;
  padding: 0 3px;
  font-size: 11.5px;
}
.parameter-mode.compact button[aria-pressed='true'] {
  box-shadow: none;
  background: var(--klein);
  color: white;
}
.parameter-mode.compact button::before {
  width: 5px;
  height: 5px;
  border: 0;
}
.parameter-mode.compact button[aria-pressed='true']::before {
  background: currentColor;
}
/* Three segments plus the pixel estimate share a single compact card row. */
@container (max-width: 224px) {
  .parameter-mode.size-mode.compact button::before {
    display: none;
  }
}
:where([data-design='classic']) .parameter-mode {
  background: var(--surface);
  border: 1px solid var(--border);
}
:where([data-design='classic']) .parameter-mode button[aria-pressed='true'] {
  color: var(--selection-fg);
  background: var(--selection-bg);
  box-shadow: none;
}
:where([data-design='classic']) .parameter-mode.compact button + button {
  border-left: 1px solid var(--line);
}
</style>
