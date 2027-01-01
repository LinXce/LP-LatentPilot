<script setup lang="ts">
import { h } from 'vue'
import { uiLocale } from '../i18n/core.ts'

const emit = defineEmits<{ change: [event: Event] }>()

// The bundled Vue compiler predates <selectedcontent>. The browser mirrors
// the chosen option here so even very long names can ellipsize before the arrow.
const CurrentChoice = () =>
  'HTMLSelectedContentElement' in window ? h('button', { type: 'button' }, [h('selectedcontent')]) : null
</script>
<template>
  <!-- Chromium clones selectedcontent when the selection changes. Refresh the
       clone on locale changes too, without firing change or editing the value. -->
  <select :key="uiLocale()" class="param-select" @change="emit('change', $event)">
    <CurrentChoice />
    <slot />
  </select>
</template>
