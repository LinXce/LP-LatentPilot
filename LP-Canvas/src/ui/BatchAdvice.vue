<script setup lang="ts">
import { tx, messageMap } from '../i18n/core.ts'
import { computed } from 'vue'
import { Gauge, ListChecks, MemoryStick } from '@lucide/vue'
import { snapshot } from '../client'
import { bytes, errorMessage } from '../format'
import { batchAdjustment, type BatchAdvice } from '../flow/batchAdvice'
import { finishDraftInput } from '../flow/draftInput'
import { activePage, doc, edit } from '../flow/editor'
import { canAdjustChecked, check, checkExpired, preflight } from '../flow/preflight'
import { busy, pending } from '../run/submission'
import { closePrompt, serviceClosing } from '../desktop'

const props = defineProps<{ offer: BatchAdvice }>()
const goals = messageMap({ balanced: '均衡', throughput: '最大吞吐', memory: '最低显存' })
const locked = computed(
  () =>
    busy.value || !!pending.value || activePage.value.saving || closePrompt.value || serviceClosing.value,
)
const proposal = computed(() => {
  if (!canAdjustChecked.value || !check.value || check.value.batch_offer !== props.offer) return
  try {
    const change = batchAdjustment(doc.value, snapshot.value, check.value)
    if (change) return { change }
  } catch (cause) {
    return { error: errorMessage(cause) }
  }
})
function percent(value: number, before: number) {
  const delta = Number(((value / before - 1) * 100).toFixed(1))
  return (delta > 0 ? '+' : '') + delta + '%'
}
const diff = computed(() => {
  if (props.offer.goal === 'fit') {
    const { current: a, suggested: b, available_bytes } = props.offer
    return tx(
      '预计显存需求 {0} → {1} · 当前可用预算 {2}',
      bytes(a.planned_bytes),
      bytes(b.planned_bytes),
      bytes(available_bytes),
    )
  }
  const { current: a, suggested: b } = props.offer
  const delta = Math.round(b.peak_reserved_mib - a.peak_reserved_mib)
  return [
    tx('平均速度 {0}', percent(b.it_per_sec, a.it_per_sec)),
    tx('中位速度 {0}', percent(b.median_it_per_sec, a.median_it_per_sec)),
    delta ? tx('峰值已保留显存 {0}{1} MiB', delta > 0 ? '+' : '', delta) : tx('峰值已保留显存相同'),
  ].join(' · ')
})
function apply() {
  const next = proposal.value?.change
  finishDraftInput()
  if (!next || next !== proposal.value?.change || locked.value || checkExpired()) return
  if (edit({ nodes: next.nodes, edges: next.edges })) void preflight('train', doc.value.target, 'inspect')
}
</script>
<template>
  <section
    v-if="proposal"
    class="batch-advice summary-strip"
    :aria-label="offer.goal === 'fit' ? tx('批次显存建议') : tx('批次实测建议')"
  >
    <div class="summary">
      <strong v-if="offer.goal === 'fit'">
        <MemoryStick :size="15" />
        {{ tx('显存不足 · 建议减小微批（估算）') }}
      </strong>
      <strong v-else>
        <Gauge :size="15" />
        {{ tx('同配置实测 · {0}', goals[offer.goal]) }}
      </strong>
      <span>
        {{ tx('微批 × 累积　{0} × {1} →', offer.current.batch, offer.current.accumulation) }}
        <b>{{ offer.suggested.batch }} × {{ offer.suggested.accumulation }}</b>
      </span>
      <button v-if="proposal.change" class="outline" :disabled="!!locked" @click="apply">
        <ListChecks :size="15" />
        {{ tx('应用批次并重新预检') }}
      </button>
    </div>
    <p>{{ diff }}</p>
    <details>
      <summary>
        {{ tx('每轮 {0} 步不变 ·', offer.current.steps_per_epoch) }}
        <template v-if="offer.goal === 'fit'">{{ tx('按当前数据分桶估算') }}</template>
        <template v-else>{{ tx('{0} 组对比', offer.measurements) }}</template>
      </summary>
      <p v-if="offer.goal === 'fit'">
        {{
          tx(
            '每次更新仍用 {0} 张图。尚无同配置实测，增加累积可能降速，实际峰值也会受其他程序和临时分配影响。',
            offer.current.batch * offer.current.accumulation,
          )
        }}
      </p>
      <p v-else>
        {{
          tx(
            '最近一次 {0}，计时分桶覆盖每轮 {1} / {2} 个样本。建议组合历史最高已保留显存 {3} MiB，本次预算 {4} MiB。',
            new Date(offer.measured_at * 1000).toLocaleString(),
            offer.covered,
            offer.current.examples,
            Math.round(offer.worst_reserved_mib),
            Math.floor(offer.budget_mib),
          )
        }}
      </p>
      <p>
        {{
          tx(
            '调整后样本顺序和梯度可能变化。保留现有加速策略，只改草稿，可撤销。{0}',
            proposal.change?.isolated ? tx('共享节点会为当前分支复制。') : '',
          )
        }}
      </p>
    </details>
    <p v-if="proposal.error">{{ proposal.error }}</p>
  </section>
</template>
<style scoped>
.batch-advice {
  font-size: 13px;
  line-height: 1.6;
  padding: 10px 14px;
  border-inline-start: 3px solid var(--a);
}
.summary,
.summary strong {
  display: flex;
  align-items: center;
  gap: 5px 14px;
  flex-wrap: wrap;
}
.summary strong {
  gap: 6px;
  color: var(--a);
}
.summary button {
  margin-left: auto;
}
@media (max-width: 580px) {
  .summary button {
    margin-left: 0;
    width: 100%;
  }
}
.batch-advice p {
  margin: 5px 0;
  overflow-wrap: anywhere;
}
.batch-advice details {
  color: var(--muted);
  font-size: 12px;
}
.batch-advice summary {
  cursor: pointer;
}
</style>
