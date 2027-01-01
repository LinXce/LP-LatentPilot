<script setup lang="ts">
import { computed } from 'vue'
import { ArrowUpRight } from '@lucide/vue'
import { specs } from '../client'
import { doc, jump } from '../flow/editor'
import { effective } from '../flow/modules'
import { fieldsFor } from '../flow/fields'
import { branchIndex } from '../flow/branches'
import { display } from '../flow/labels'
import type { Block } from '../flow/types'
const props = defineProps<{ node: Block }>()
const muon = computed(() => props.node.kind === 'muon_kernel')
const destination = computed(() =>
  muon.value ? 'optimizer' : props.node.kind === 'transfer' ? 'runtime' : 'precision',
)
const key = computed(() => (muon.value ? 'training.optimizer' : 'runtime.compute_mode'))
const connections = computed(() => {
  const w = doc.value
  const { outgoing, byId } = branchIndex(w)
  const found = new Map<string, Block>()
  // Only the typed kernel host may add an intermediate hop.
  function visit(source: Block, nested: boolean) {
    for (const edge of outgoing.get(source.id) ?? []) {
      if (edge.port !== source.kind || edge.out !== source.kind) continue
      const parent = byId.get(edge.target)
      if (parent?.kind === destination.value) found.set(parent.id, parent)
      else if (!nested && parent?.kind === 'kernels') visit(parent, true)
    }
  }
  visit(props.node, false)
  return [...found.values()].map((parent) => {
    const p = effective(w, parent, specs.value)
    const mode = p[key.value] ?? fieldsFor(parent)[key.value]?.default
    const label = muon.value
      ? display(mode)
      : mode === 'deterministic'
        ? '确定性 · 不启用'
        : p['runtime.kernel_mode'] === 'legacy' && props.node.kind !== 'transfer'
          ? '原有算子'
          : display(mode)
    return { parent, label }
  })
})
</script>
<template>
  <section class="kernel-targets">
    <p v-if="muon" class="tip">同形分组可单独开启。融合更新还需要使用加速模式。</p>
    <p v-else-if="node.kind === 'kernels'" class="tip">
      融合只在加速模式下生效。训练日志会记录实际使用和回退次数。
    </p>
    <p v-else-if="node.kind === 'ffn_kernel'" class="tip">
      MOSS LoRA 分块行数设为 -1 自动选择，设为 0 关闭。
    </p>
    <p v-else-if="node.kind === 'lora_kernel' || node.kind === 'int8_kernel'" class="tip">
      需要 INT8 加速。未通过本机校验的形状沿用原有算子。
    </p>
    <p v-else-if="node.kind === 'transfer'" class="tip">
      预取会增加系统内存占用。可在日志中核对实际搬运情况。
    </p>
    <p v-else class="tip">优先尝试所选后端。训练日志会显示抽样记录。</p>
    <button v-for="({ parent, label }, i) in connections" :key="parent.id" @click="jump(parent.id, key)">
      <ArrowUpRight :size="14" />
      <span>
        {{ parent.label || specs[parent.kind].title + (connections.length > 1 ? ' ' + (i + 1) : '') }}
      </span>
      <strong>{{ label }}</strong>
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
