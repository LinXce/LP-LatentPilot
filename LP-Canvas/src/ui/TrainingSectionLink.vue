<script setup lang="ts">
import { icons, color } from '../flow/visual'

// Keep the directory independent of field values and the expanded editor.
defineProps<{
  id: string
  kind: string
  name: string
  heading?: string
  issues: number
  warning?: string
  active: boolean
}>()
defineEmits<{ choose: [id: string] }>()
</script>
<template>
  <h3 v-if="heading">{{ heading }}</h3>
  <button
    :aria-current="active"
    :aria-label="name"
    :aria-description="warning"
    :title="name"
    @click="$emit('choose', id)"
  >
    <component :is="icons[kind] || icons.unknown" :size="16" :style="{ color: color(kind) }" />
    <span>{{ name }}</span>
    <b v-if="issues" class="count" :title="warning">{{ issues }}</b>
    <i v-else class="section-marker" aria-hidden="true" />
  </button>
</template>
