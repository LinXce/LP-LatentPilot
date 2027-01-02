<script setup lang="ts">
import { engineMessage } from '../i18n/engine.ts'
import { tx, messageMap } from '../i18n/core.ts'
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
    return tx('所有块已安排卸载，没有多余的常驻投影可迁移。')
  const loaded = props.profile?.loaded
  const formats =
    loaded &&
    Object.entries(loaded)
      .filter(([key, n]) => n > 0 && /^(INT8|FP8|NVFP4|NF4|W4A8|W6A8)\b/.test(key))
      .map(([key]) => key)
  if (formats?.length === 0) return tx('当前主干没有可单独迁移的量化投影。')
  const label = formats?.join(tx('、')) ?? tx('量化')
  return tx('显存紧张时，可在两次更新之间把部分 {0} 冻结投影移回内存，余量稳定后逐块恢复。', label)
})
const checkpointLabels = messageMap({
  off: '已关闭',
  compact: '分段重算与卸载',
  host: '重算并卸载激活',
  fixed: '固定重算',
  selective: '按启动余量选择性重算',
  adaptive: '自适应重算',
})
const policies = messageMap({ balanced: '均衡', speed: '速度优先', memory: '显存优先' })
const placement = computed(() => {
  const p = props.schedule
  if (p.checkpoint === 'compact') return tx('全部 {0} 块', p.depth)
  if (!p.automatic) return tx('固定 {0} 块', p.manual_blocks)
  if (p.planned_blocks === 0 && p.available_bytes != null && !p.manual_blocks && !p.shortfall_bytes)
    return tx('预计全部驻留 · {0} 块', p.depth)
  if (p.pipeline_blocks != null) {
    const mode =
      p.pipeline_blocks === p.depth
        ? tx('全流水 · {0} 块', p.depth)
        : tx('流水 {0} 块 · 驻留 {1} 块', p.pipeline_blocks, p.depth - p.pipeline_blocks)
    return p.manual_blocks ? tx('手动下限 {0} 块 · {1}', p.manual_blocks, mode) : mode
  }
  return tx(
    '手动下限 {0} 块 · {1}',
    p.manual_blocks,
    p.planned_blocks == null ? tx('启动时确定') : tx('预计至少 {0} 块', p.planned_blocks),
  )
})
</script>
<template>
  <section class="placement-review" :aria-label="tx('显存调度')">
    <header>
      <Cpu :size="15" />
      <strong>{{ tx('显存调度') }}</strong>
      <span v-if="schedule.available_bytes != null">
        {{ tx('{0} · 规划可用 {1}', schedule.device, bytes(schedule.available_bytes)) }}
      </span>
    </header>
    <dl>
      <dt>{{ schedule.pipeline_blocks != null ? tx('冻结权重') : tx('卸载块数') }}</dt>
      <dd>{{ placement }}</dd>
      <template v-if="schedule.prefetch_host_limited || schedule.prefetch_host_bytes">
        <dt>{{ tx('权重预取') }}</dt>
        <dd v-if="schedule.prefetch_host_limited">{{ tx('系统内存余量不足，预计按需换入') }}</dd>
        <dd v-else-if="schedule.prefetch_host_bytes && schedule.pipeline_window_bytes">
          {{
            tx(
              '主存数据 {0} · 显存窗口 {1}',
              bytes(schedule.prefetch_host_bytes),
              bytes(schedule.pipeline_window_bytes),
            )
          }}
        </dd>
        <dd v-else-if="schedule.prefetch_host_bytes">
          {{
            tx(
              '{0} · 数据约 {1}',
              schedule.prefetch_staging ? tx('双缓冲暂存') : tx('预取缓冲'),
              bytes(schedule.prefetch_host_bytes),
            )
          }}
        </dd>
      </template>
      <dt>{{ tx('梯度检查点') }}</dt>
      <dd>
        <template v-if="schedule.auto_checkpoint">{{ tx('自动 ·') }}</template>
        {{ schedule.checkpoint_eager ? tx('预计免重算') : checkpointLabels[schedule.checkpoint] }}
        <template v-if="schedule.checkpoint === 'adaptive'">· {{ policies[schedule.policy] }}</template>
      </dd>
    </dl>
    <p v-if="schedule.auto_checkpoint && schedule.checkpoint_reason">
      {{ tx('{0}。', engineMessage(schedule.checkpoint_reason)) }}
      <template v-if="schedule.eager_bytes && !schedule.checkpoint_eager">
        {{
          tx('{0} 个块全部免重算预计需额外 {1}。', schedule.checkpoint_span, bytes(schedule.eager_bytes))
        }}
      </template>
      <template v-else-if="schedule.eager_bytes">
        {{
          tx(
            '预计为 {0} 个块保留约 {1} 的额外激活。',
            schedule.checkpoint_span,
            bytes(schedule.eager_bytes),
          )
        }}
      </template>
      {{ tx('启动时按实际余量复核。') }}
    </p>
    <p v-else-if="schedule.checkpoint === 'adaptive'">
      {{ tx('优先保留能放下的中间结果，显存紧张时增加重算。实际范围取决于启动时余量和算子支持。') }}
    </p>
    <p v-if="schedule.checkpoint === 'off'">
      {{ tx('按当前设置关闭重算，依赖它的缓存和 FFN 分块不启用。') }}
    </p>
    <p v-if="operators?.ffn_chunks === 'candidate'">
      {{ tx('超过行数上限时使用 FFN 分块，保留检查点并跳过整块缓存。') }}
    </p>
    <p v-if="schedule.pipeline_blocks != null">
      <template
        v-if="schedule.pipeline_reference != null && schedule.pipeline_blocks > schedule.pipeline_reference"
      >
        {{
          tx(
            '均衡模式尝试多卸载 {0} 块以节省显存。',
            schedule.pipeline_blocks - schedule.pipeline_reference,
          )
        }}
      </template>
      {{ tx('预计先用双缓冲预取。训练中测量等待权重的时间，再决定是否增加预取或驻留。') }}
    </p>
    <p v-else-if="schedule.dynamic_offload">
      {{ migration }}
      <template v-if="schedule.margin_bytes">
        {{ tx('训练预留已增加 {0} 余量。', bytes(schedule.margin_bytes)) }}
      </template>
    </p>
    <p v-if="schedule.shortfall_bytes" class="placement-warning">
      {{
        tx(
          '{0}还差约 {1}。可减少批量或调整卸载设置。',
          schedule.available_bytes == null ? tx('按显存预算') : tx('按当前规划'),
          bytes(schedule.shortfall_bytes),
        )
      }}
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
