<script setup lang="ts">
import { computed } from 'vue'
import { Cpu } from '@lucide/vue'
import type { MemorySchedule, ProjectionStorage } from '../flow/checkReport'
import { bytes } from '../format'

const props = defineProps<{
  schedule: MemorySchedule
  operators?: Record<string, string>
  profile?: ProjectionStorage
}>()
const migration = computed(() => {
  const { depth, planned_blocks, manual_blocks } = props.schedule
  if (depth && (planned_blocks ?? manual_blocks) >= depth)
    return '所有块已安排卸载，没有多余的常驻投影可迁移。'
  const loaded = props.profile?.loaded
  const formats =
    loaded &&
    Object.entries(loaded)
      .filter(([key, n]) => n > 0 && /^(INT8|FP8|NVFP4|W4A8|W6A8)\b/.test(key))
      .map(([key]) => key)
  if (formats?.length === 0) return '当前主干没有可单独迁移的量化投影。'
  const label = formats?.join('、') ?? '量化'
  return `显存紧张时，可在两次更新之间把部分 ${label} 冻结投影移回内存，余量稳定后逐块恢复。`
})
const checkpointLabels = {
  off: '已关闭',
  compact: '分段重算与卸载',
  host: '重算并卸载激活',
  fixed: '固定重算',
  selective: '按启动余量选择性重算',
  adaptive: '自适应重算',
}
const policies = { balanced: '均衡', speed: '速度优先', memory: '显存优先' }
const placement = computed(() => {
  const p = props.schedule
  if (p.checkpoint === 'compact') return '全部 ' + p.depth + ' 块'
  if (!p.automatic) return '固定 ' + p.manual_blocks + ' 块'
  return (
    '手动下限 ' +
    p.manual_blocks +
    ' 块 · ' +
    (p.planned_blocks == null ? '启动时确定' : '预计至少 ' + p.planned_blocks + ' 块')
  )
})
</script>
<template>
  <section class="placement-review" aria-label="显存调度">
    <header>
      <Cpu :size="15" />
      <strong>显存调度</strong>
      <span v-if="schedule.available_bytes != null">
        {{ schedule.device }} · 规划可用 {{ bytes(schedule.available_bytes) }}
      </span>
    </header>
    <dl>
      <dt>卸载块数</dt>
      <dd>{{ placement }}</dd>
      <template v-if="schedule.prefetch_host_limited || schedule.prefetch_host_bytes">
        <dt>权重预取</dt>
        <dd v-if="schedule.prefetch_host_limited">系统内存余量不足，预计按需换入</dd>
        <dd v-else-if="schedule.prefetch_host_bytes">
          {{ schedule.prefetch_staging ? '双缓冲暂存' : '预取缓冲' }} · 数据约
          {{ bytes(schedule.prefetch_host_bytes) }}
        </dd>
      </template>
      <dt>梯度检查点</dt>
      <dd>
        <template v-if="schedule.auto_checkpoint">自动 ·</template>
        {{ schedule.checkpoint_eager ? '预计免重算' : checkpointLabels[schedule.checkpoint] }}
        <template v-if="schedule.checkpoint === 'adaptive'">· {{ policies[schedule.policy] }}</template>
      </dd>
    </dl>
    <p v-if="schedule.auto_checkpoint && schedule.checkpoint_reason">
      {{ schedule.checkpoint_reason }}。
      <template v-if="schedule.eager_bytes && !schedule.checkpoint_eager">
        {{ schedule.checkpoint_span }} 个块全部免重算预计需额外 {{ bytes(schedule.eager_bytes) }}。
      </template>
      <template v-else-if="schedule.eager_bytes">
        预计为 {{ schedule.checkpoint_span }} 个块保留约 {{ bytes(schedule.eager_bytes) }} 的额外激活。
      </template>
      启动时按实际余量复核。
    </p>
    <p v-else-if="schedule.checkpoint === 'adaptive'">
      优先保留能放下的中间结果，显存紧张时增加重算。实际范围取决于启动时余量和算子支持。
    </p>
    <p v-if="schedule.checkpoint === 'off'">按当前设置关闭重算，依赖它的缓存和 FFN 分块不启用。</p>
    <p v-if="operators?.ffn_chunks === 'candidate'">
      超过行数上限时使用 FFN 分块，保留检查点并跳过整块缓存。
    </p>
    <p v-if="schedule.dynamic_offload">
      {{ migration }}
      <template v-if="schedule.margin_bytes">
        训练预留已增加 {{ bytes(schedule.margin_bytes) }} 余量。
      </template>
    </p>
    <p v-if="schedule.shortfall_bytes" class="placement-warning">
      {{ schedule.available_bytes == null ? '按显存预算' : '按当前规划' }}还差约
      {{ bytes(schedule.shortfall_bytes) }}。可减少批量或调整卸载设置。
    </p>
  </section>
</template>
<style scoped>
.placement-review {
  background: var(--panel);
  border-inline-start: 3px solid var(--a);
  padding: 10px 14px;
  margin-block: 12px;
  overflow-wrap: anywhere;
}
.placement-review header {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  color: var(--a);
}
.placement-review header span {
  margin-inline-start: auto;
  font-size: 12px;
  color: var(--muted);
}
.placement-review dl {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 4px 16px;
  margin: 8px 0 0;
}
.placement-review dd {
  margin: 0;
  font-weight: 600;
}
.placement-review p {
  font-size: 13px;
  margin: 5px 0 0;
  color: var(--muted);
}
.placement-review .placement-warning {
  color: var(--warn, var(--fg));
  font-weight: 600;
}
</style>
