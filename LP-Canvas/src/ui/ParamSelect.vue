<script setup lang="ts">
import { h } from 'vue'

const emit = defineEmits<{ change: [event: Event] }>()

// The bundled Vue compiler predates <selectedcontent>. The browser mirrors
// the chosen option here so even very long names can ellipsize before the arrow.
const CurrentChoice = () =>
  'HTMLSelectedContentElement' in window ? h('button', { type: 'button' }, [h('selectedcontent')]) : null
</script>
<template>
  <select class="param-select" @change="emit('change', $event)">
    <CurrentChoice />
    <slot />
  </select>
</template>
