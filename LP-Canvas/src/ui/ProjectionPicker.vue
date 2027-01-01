<script setup lang="ts">
import { projections } from '../flow/layers'
const props = defineProps<{ values: string[]; disabled: boolean }>()
const emit = defineEmits<{ change: [values: string[]] }>()
function toggle(id: string) {
  const chosen = new Set(props.values)
  if (chosen.has(id)) chosen.delete(id)
  else chosen.add(id)
  emit(
    'change',
    projections.filter((k) => chosen.has(k)),
  )
}
</script>
<template>
  <div class="pick-projections">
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
  min-width: 20%;
  padding: 5px;
  border: 1px solid var(--border);
}
button[aria-pressed='true'] {
  background: var(--a);
  color: var(--surface);
}
</style>
