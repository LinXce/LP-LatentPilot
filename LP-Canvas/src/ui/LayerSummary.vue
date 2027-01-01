<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ChevronDown } from '@lucide/vue'
import { snapshot } from '../client'
import { modelProfile } from '../flow/layers'
import { effective } from '../flow/modules'
import { loraName } from '../flow/adapterMode'
import { layerPlan, parentAdapters, stateSize } from '../flow/layerPlan'
import type { Block, Workflow } from '../flow/types'

const props = defineProps<{ flow: Workflow; node: Block }>()
const summary = computed(() => {
  const { flow, node } = props
  const parents = parentAdapters(flow, node)
  const host = parents.length === 1 ? parents[0] : node
  const layout = modelProfile(flow, host, snapshot.value)
  const plan = layerPlan(flow, host, snapshot.value)
  if (!plan || !layout) return
  const counts = plan.conflict ? undefined : stateSize(flow, host, plan.parameters, snapshot.value)
  const sizes = counts && [counts[0], counts[counts.length - 1]].map((n) => n.toFixed(1))
  const params = effective(flow, host)
  return {
    ...plan,
    layout,
    method: loraName(params['lora.dora'], params['lora.up_lr_ratio']),
    fromParent: host !== node,
    size: sizes && [...new Set(sizes)].join('–'),
  }
})
</script>
<template>
  <template v-if="summary">
    <p v-if="summary.conflict && summary.fromParent" class="warning hint">{{ summary.conflict }}</p>
    <details v-else-if="!summary.conflict" class="layer-plan inset-panel">
      <summary>
        <span>{{ tx('整份 {0} · {1} 个投影', summary.method, summary.count) }}</span>
        <ChevronDown class="disclosure-arrow" :size="15" aria-hidden="true" />
        <strong>{{ tx('{0} 个参数', summary.parameters.toLocaleString()) }}</strong>
        <span v-if="summary.size">{{ tx('设备训练状态约 {0} MiB', summary.size) }}</span>
      </summary>
      <p>
        {{
          tx(
            '按 {0} 的 {1} 层结构和当前训练范围估算。以预检读取底模后的结果为准。',
            summary.layout.title,
            summary.layout.depth,
          )
        }}
      </p>
      <p v-if="summary.size">
        {{
          tx('按各任务的权重、梯度、优化器状态和设备上的 EMA 计算。另需为底模、激活和临时张量留出空间。')
        }}
      </p>
    </details>
  </template>
</template>
<style scoped>
.layer-plan {
  padding: 8px 12px;
  background: var(--panel);
  color: var(--muted);
  font-size: 12px;
  line-height: 1.65;
  font-variant-numeric: tabular-nums;
}
summary {
  cursor: pointer;
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 2px 8px;
  overflow-wrap: anywhere;
}
summary strong,
summary span:last-child {
  grid-column: 1 / -1;
}
summary strong {
  color: var(--a);
  font-size: 14px;
}
.layer-plan p {
  margin: 6px 0 0;
}
</style>
