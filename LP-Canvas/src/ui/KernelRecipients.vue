<script setup lang="ts">
import { computed } from 'vue'
import { ArrowUpRight } from '@lucide/vue'
import { doc, jump } from '../flow/editor'
import { effective } from '../flow/modules'
import { branchIndex } from '../flow/branches'
import { display } from '../flow/labels'
import type { Block } from '../flow/types'
const props = defineProps<{ node: Block }>()
const connections = computed(() => {
  const { outgoing, byId } = branchIndex(doc.value)
  return (outgoing.get(props.node.id) ?? []).flatMap((edge) => {
    const parent = byId.get(edge.target)
    if (edge.port !== 'kernels' || parent?.kind !== 'precision') return []
    const mode = effective(doc.value, parent)['runtime.compute_mode'] ?? 'deterministic'
    return [{ parent, mode }]
  })
})
</script>
<template>
  <section class="kernel-targets">
    <p class="tip">只在加速模式下生效。不会自动更换设备或精度，实际启用和回退情况可在训练日志中查看。</p>
    <button
      v-for="({ parent, mode }, i) in connections"
      :key="parent.id"
      @click="jump(parent.id, 'runtime.compute_mode')"
    >
      <ArrowUpRight :size="14" />
      <span>{{ parent.label || '计算与精度' + (connections.length > 1 ? ' ' + (i + 1) : '') }}</span>
      <strong>{{ mode === 'deterministic' ? '确定性 · 不启用' : display(mode) }}</strong>
    </button>
  </section>
</template>
<style scoped>
.kernel-targets button {
  width: 100%;
  justify-content: flex-start;
  font-size: 12px;
  color: var(--a);
  padding: 5px 2px;
}
.kernel-targets button span {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  text-align: left;
}
.kernel-targets strong {
  font-weight: 500;
}
</style>
