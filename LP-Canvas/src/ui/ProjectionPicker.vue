<script setup lang="ts">
import { tx } from '../i18n/core.ts'
const props = defineProps<{
  projections: string[]
  values: string[]
  disabled: boolean
  optionalAll?: boolean
}>()
const emit = defineEmits<{ change: [values: string[]] }>()
function toggle(id: string) {
  const chosen = new Set(props.values)
  if (chosen.has(id)) chosen.delete(id)
  else chosen.add(id)
  emit(
    'change',
    props.projections.filter((k) => chosen.has(k)),
  )
}
</script>
<template>
  <div class="pick-projections">
    <button
      v-if="optionalAll"
      :aria-pressed="!values.length"
      :disabled="disabled"
      @click="emit('change', [])"
    >
      {{ tx('全部训练投影') }}
    </button>
    <button
      v-for="key in projections"
      :key="key"
      :disabled="disabled"
      :aria-pressed="values.includes(key)"
      @click="toggle(key)"
    >
      {{ key.length === 1 ? key.toUpperCase() : key }}
    </button>
  </div>
</template>
<style scoped>
.pick-projections {
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
}
button {
  flex: 1;
  min-width: max(20%, max-content);
  padding: 5px;
  border: 1px solid var(--border);
}
button[aria-pressed='true'] {
  background: var(--a);
  color: var(--surface);
}
</style>
