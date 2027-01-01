<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import ParamSelect from './ParamSelect.vue'
import { checkpointChoice, checkpointKey } from '../flow/checkpointMode'
import { setField } from '../flow/fields'
import type { Block } from '../flow/types'
const props = defineProps<{ node: Block; field: string }>()
function pick(e: Event) {
  const value = (e.target as HTMLSelectElement).value
  setField(props.node, props.field, value === 'auto' ? 'auto' : value === '' ? undefined : value === 'true')
}
</script>
<template>
  <ParamSelect
    :value="field === checkpointKey ? checkpointChoice(node) : String(node.params[field] ?? '')"
    @change="pick"
  >
    <option v-if="field === checkpointKey" value="auto">{{ tx('自动') }}</option>
    <option v-else value="">{{ tx('跟随策略') }}</option>
    <option value="true">{{ tx('开启') }}</option>
    <option value="false">{{ tx('关闭') }}</option>
  </ParamSelect>
</template>
