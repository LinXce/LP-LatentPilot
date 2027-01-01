<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { Gauge } from '@lucide/vue'
import { snapshot, online } from '../client'
import { readonly } from '../flow/editor'
import type { Block } from '../flow/types'
import { openTuning } from './useTuning'
defineProps<{ node: Block }>()
</script>

<template>
  <button
    v-if="!readonly && online && snapshot.capabilities.features.includes('local_tuning')"
    class="outline tuning-button"
    type="button"
    aria-haspopup="dialog"
    @click="openTuning(node)"
  >
    <Gauge :size="15" />
    {{ tx('本机测速') }}
  </button>
</template>
<style scoped>
.tuning-button {
  color: var(--a);
  font-size: 13px;
}
.inspector .tuning-button {
  margin-bottom: 8px;
  width: 100%;
}
</style>
