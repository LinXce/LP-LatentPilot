<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ArrowUpRight } from '@lucide/vue'
import { specs } from '../client'
import { doc, jump } from '../flow/editor'
import { effective } from '../flow/modules'
import { fieldsFor } from '../flow/fields'
import { branchIndex } from '../flow/branches'
import { canFollowPolicy } from '../flow/acceleration'
import { optimizerFor } from '../flow/operatorContext'
import { display } from '../flow/labels'
import type { Block } from '../flow/types'
const props = defineProps<{ node: Block }>()
const optimizerNode = computed(() => props.node.kind === 'muon_kernel')
const optimizer = computed(() => optimizerFor(doc.value, props.node, fieldsFor(props.node)))
const method = computed(() => fieldsFor(props.node)['components.adapter']?.default)
const lokr = computed(() => method.value === 'lokr')
const moss = computed(() =>
  String(fieldsFor(props.node)['components.base_model']?.default).startsWith('moss_image_'),
)
const destination = computed(() =>
  optimizerNode.value ? 'optimizer' : props.node.kind === 'transfer' ? 'runtime' : 'precision',
)
const key = computed(() => (optimizerNode.value ? 'training.optimizer' : 'runtime.compute_mode'))
const connections = computed(() => {
  const w = doc.value
  const { outgoing, byId } = branchIndex(w)
  const found = new Map<string, Block>()
  // Only the typed kernel host may add an intermediate hop.
  function visit(source: Block, nested: boolean) {
    for (const edge of outgoing.get(source.id) ?? []) {
      if (edge.port !== source.kind || edge.out !== source.kind) continue
      const parent = byId.get(edge.target)
      if (
        parent &&
        (parent.kind === destination.value || (!optimizerNode.value && parent.kind === 'runtime'))
      )
        found.set(parent.id, parent)
      else if (!nested && parent?.kind === 'kernels') visit(parent, true)
    }
  }
  visit(props.node, false)
  return [...found.values()].map((parent) => {
    const p = effective(w, parent, specs.value)
    const mode = p[key.value] ?? fieldsFor(parent)[key.value]?.default
    const label = optimizerNode.value
      ? display(mode)
      : canFollowPolicy(parent, key.value, w) && !(key.value in p)
        ? tx('跟随策略')
        : mode === 'deterministic'
          ? tx('确定性 · 不启用')
          : p['runtime.kernel_mode'] === 'legacy' && props.node.kind !== 'transfer'
            ? tx('原有算子')
            : display(mode)
    return { parent, label }
  })
})
</script>
<template>
  <section class="kernel-targets">
    <p v-if="optimizerNode && optimizer === 'adamw'" class="tip">
      {{ tx('普通 AdamW 在 CUDA 加速模式下自动使用融合更新。') }}
    </p>
    <p v-else-if="optimizerNode && optimizer && optimizer !== 'muon'" class="tip">
      {{ tx('{0} 使用自身的更新方式，无需额外设置。', display(optimizer)) }}
    </p>
    <p v-else-if="optimizerNode && !optimizer" class="tip">
      {{ tx('连接「优化器与学习率」后，显示所选优化器的对应设置。') }}
    </p>
    <p v-else-if="optimizerNode" class="tip">
      {{ tx('Muon 的两项精度可独立选择。融合更新需要开启同形分组和加速模式。') }}
    </p>
    <p v-else-if="node.kind === 'kernels'" class="tip">
      {{ tx('融合只在加速模式下生效。训练日志会记录实际使用和回退次数。') }}
    </p>
    <p v-else-if="node.kind === 'ffn_kernel' && !moss" class="tip">
      {{ tx('前馈分块和门控缓存仅适用于 MOSS，当前底模使用自身的前馈计算。') }}
    </p>
    <p
      v-else-if="
        (node.kind === 'ffn_kernel' || node.kind === 'lora_kernel') &&
        (method === 'loha' || method === 'boft')
      "
      class="tip"
    >
      {{ tx('LoHa 和 BOFT 使用各自的微调计算。底模仍可使用低精度算子，LoRA 和 LoKr 专用融合不参与。') }}
    </p>
    <p v-else-if="node.kind === 'ffn_kernel'" class="tip">
      {{
        lokr
          ? tx('MOSS LoKr 的门控缓存需要残差融合、梯度重算和可用的激活缓存。')
          : tx('MOSS LoRA 分块行数设为 -1 自动选择，设为 0 关闭。')
      }}
    </p>
    <p v-else-if="node.kind === 'lora_kernel' && lokr && !moss" class="tip">
      {{ tx('当前底模使用原生 LoKr 计算，因子混合和残差融合仅适用于 MOSS。') }}
    </p>
    <p v-else-if="node.kind === 'lora_kernel' && lokr" class="tip">
      {{
        tx('MOSS LoKr 可独立调节因子混合与残差融合。残差融合需要 INT8 矩阵融合，关闭后也会停用门控缓存。')
      }}
    </p>
    <p v-else-if="node.kind === 'lora_kernel'" class="tip">
      {{ tx('需要 INT8 加速。MOSS 可合并 QKV 或按投影共享 INT8。下投影精度会影响训练，续训保持原设置。') }}
    </p>
    <p v-else-if="node.kind === 'int8_kernel'" class="tip">
      {{ tx('FP8 解码用于 BF16 加速。ConvRot 仅用于带旋转的 INT8 权重。这里的开关不改变底模存储格式。') }}
    </p>
    <p v-else-if="node.kind === 'norm_kernel'" class="tip">
      {{ tx('MOSS 与 Anima 可融合 128 维注意力头的归一化和旋转。关闭后分步计算。') }}
    </p>
    <p v-else-if="node.kind === 'transfer'" class="tip">
      {{ tx('预取会增加系统内存占用。可在日志中核对实际搬运情况。') }}
    </p>
    <p v-else class="tip">{{ tx('优先尝试所选后端。训练日志会显示抽样记录。') }}</p>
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
