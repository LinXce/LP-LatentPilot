<script setup lang="ts">
defineProps<{ keys: string }>()
</script>

<template>
  <kbd class="key-hint" :aria-label="keys">
    <kbd v-for="key in keys.split(' + ')" :key="key" class="keycap" :class="{ comma: key === ',' }">
      {{ key }}
    </kbd>
  </kbd>
</template>

<style scoped>
.key-hint {
  display: inline-flex;
  align-items: center;
  vertical-align: middle;
  gap: 3px;
  flex: none;
  white-space: nowrap;
}
.keycap {
  display: inline-grid;
  flex: none;
  place-items: center;
  min-width: 19px;
  height: 19px;
  padding: 0 4px;
  color: var(--a);
  background: var(--surface);
  border: 1px solid color-mix(in srgb, var(--a) 52%, var(--line));
  border-radius: 3px;
  box-shadow: 0 1px 0 var(--offset);
  font:
    600 11px/1 var(--mono),
    var(--sans);
  text-transform: uppercase;
}
.keycap.comma {
  font-size: 15px;
  line-height: 8px;
  padding: 0 3px 9px;
}
</style>
