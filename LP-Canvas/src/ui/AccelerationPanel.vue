<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch } from 'vue'
import { ListChecks } from '@lucide/vue'
import { online, snapshot } from '../client'
import { errorMessage } from '../format'
import { doc, readonly } from '../flow/editor'
import { policyOf, type AccelerationPlan } from '../flow/acceleration'
import { tuningContext } from '../flow/tuning'
import type { Block } from '../flow/types'
import { previewPlan } from './useTuning'
import StrategyPicker from './StrategyPicker.vue'
import AccelerationDetails from './AccelerationDetails.vue'
import TuningButton from './TuningButton.vue'

const props = defineProps<{ node: Block }>()
const supported = computed(() => snapshot.value.capabilities.features.includes('acceleration_policy'))
const target = computed(() => tuningContext(doc.value, props.node, snapshot.value).target)
const preview = shallowRef<AccelerationPlan>()
const error = ref('')
const pending = ref(false)
let request = 0
watch([doc, online, snapshot, () => props.node.id], () => {
  request++
  error.value = ''
  pending.value = false
  preview.value = undefined
})
async function showPlan() {
  if (!target.value || pending.value) return
  const token = ++request
  pending.value = true
  error.value = ''
  try {
    const result = await previewPlan(doc.value, target.value.id)
    if (token === request) preview.value = result
  } catch (e) {
    if (token === request) error.value = errorMessage(e)
  } finally {
    if (token === request) pending.value = false
  }
}
</script>
<template>
  <div class="acceleration-panel">
    <StrategyPicker :node="node" />
    <div v-if="online && !readonly" class="acceleration-actions">
      <button
        v-if="supported && policyOf(node) !== 'custom' && target"
        class="outline"
        :disabled="pending"
        @click="showPlan"
      >
        <ListChecks :size="15" />
        {{ pending ? tx('读取设置…') : preview ? tx('刷新方案') : tx('查看方案') }}
      </button>
      <TuningButton :node="node" />
    </div>
    <p v-if="error" class="tip" role="status">{{ error }}</p>
    <AccelerationDetails v-if="preview" :plan="preview" preview />
  </div>
</template>
<style scoped>
.acceleration-panel {
  min-width: 0;
  margin: 0 0 10px;
}
.acceleration-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.acceleration-actions :is(button, .tuning-button) {
  margin: 0;
  width: auto;
  flex: 1;
  font-size: 13px;
  justify-content: center;
  white-space: nowrap;
}
</style>
