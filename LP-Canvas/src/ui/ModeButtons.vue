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
  border: 1px solid var(--border);
  background: var(--surface);
}
.parameter-mode button {
  gap: 5px;
  min-height: 32px;
  padding: 0 10px;
  font-size: 13px;
  font-weight: 550;
  color: var(--fg);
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
}
.parameter-mode button[aria-pressed='false']:enabled:hover {
  color: var(--a);
  background: var(--raised);
  box-shadow: inset 0 0 0 1px var(--a);
}
.parameter-mode button:focus-visible {
  position: relative;
  outline-offset: 1px;
  box-shadow: 0 0 0 1px var(--surface);
}
.parameter-mode button[aria-pressed='true'] {
  background: var(--klein);
  color: white;
}
.parameter-mode button[aria-pressed='true']::before {
  color: inherit;
  background: radial-gradient(circle, currentColor 38%, transparent 45%);
}
.parameter-mode.compact button {
  min-height: 22px;
  gap: 2px;
  padding: 0 3px;
  font-size: 11.5px;
}
.parameter-mode.compact button + button {
  border-left: 1px solid var(--line);
}
.parameter-mode.compact button::before {
  width: 5px;
  height: 5px;
  border: 0;
}
.parameter-mode.compact button[aria-pressed='true']::before {
  background: currentColor;
}
</style>
