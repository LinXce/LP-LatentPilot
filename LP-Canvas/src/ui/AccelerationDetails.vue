<script setup lang="ts">
import { engineMessage } from '../i18n/engine.ts'
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ChevronDown, Zap } from '@lucide/vue'
import { explainSaving, policies, type AccelerationPlan } from '../flow/acceleration'
import { display, label } from '../flow/labels'
import { operatorAdapter } from '../flow/operatorContext'
import OperatorCandidates from './OperatorCandidates.vue'
const props = defineProps<{ plan: AccelerationPlan; preview?: boolean }>()
const card = computed(() => props.plan.machine)
const locked = computed(() =>
  props.plan.locked.filter((key) => {
    const method = operatorAdapter('runtime.' + key)
    return !method || method === props.plan.adapter
  }),
)
const gib = (mib: number) => (mib / 1024).toFixed(1) + ' GiB'
const summary = computed(() =>
  props.plan.source === 'history' ? tx('本机测速') : props.preview ? tx('预估方案') : tx('规则选择'),
)
</script>
<template>
  <details class="acceleration-details" :open="preview">
    <summary>
      <Zap :size="15" />
      <strong>{{ policies[plan.strategy] }}</strong>
      <span>{{ summary }} · {{ display(plan.mode) }}</span>
      <ChevronDown :size="15" />
    </summary>
    <div class="decision-body">
      <p>
        {{ card?.name || plan.device?.toUpperCase() || tx('当前设备') }} · {{ display(plan.model) }} ·
        {{ display(plan.adapter) }}
      </p>
      <p v-if="plan.budget_mib">
        {{ tx('加速策略参考上限 {0}', gib(plan.budget_mib)) }}
        <template v-if="card">{{ tx('，显卡总容量 {0}', gib(card.total_mib)) }}</template>
        {{ tx('。实际峰值受训练负载影响。') }}
      </p>
      <p v-if="plan.evidence" class="evidence">
        {{
          tx(
            '{0} · {1} · {2} 组可比方案',
            new Date(plan.evidence.measured_at * 1000).toLocaleDateString(),
            plan.evidence.multi_bucket ? tx('多分辨率') : tx('单组'),
            plan.evidence.compared,
          )
        }}
        <br />
        {{
          tx(
            '所选组合实测 {0} 次 · 最近 {1} it/s · 最高已保留 {2}',
            plan.evidence.repeats,
            plan.evidence.it_per_sec.toFixed(3),
            gib(plan.evidence.peak_reserved_mib),
          )
        }}
        <template v-if="plan.evidence.saving">
          <br />
          {{ explainSaving(plan.evidence.saving) }}
        </template>
      </p>
      <p v-for="reason in plan.reasons" :key="reason">{{ engineMessage(reason) }}</p>
      <dl v-if="Object.keys(plan.changes).length">
        <div v-for="(value, key) in plan.changes" :key="key">
          <dt>{{ label('runtime.' + key) }}</dt>
          <dd>{{ display(value) }}</dd>
        </div>
      </dl>
      <OperatorCandidates v-if="plan.candidates" :states="plan.candidates" />
      <p v-else-if="plan.operators.length">
        {{ tx('候选算子包括{0}。实际调用见训练日志。', plan.operators.join(tx('、'))) }}
      </p>
      <details v-if="locked.length" class="locked">
        <summary>
          <ChevronDown :size="13" />
          {{ tx('手动设置优先 · 已固定 {0} 项', locked.length) }}
        </summary>
        <p>{{ locked.map((k) => label('runtime.' + k)).join(tx('、')) }}</p>
      </details>
      <p v-if="preview">{{ tx('预检会核对文件和历史测速，最终组合以预检为准。') }}</p>
    </div>
  </details>
</template>
<style scoped>
.acceleration-details {
  border-block: 1px solid var(--line);
  margin: 8px 0;
  font-size: 13px;
  line-height: 1.55;
  min-width: 0;
}
.acceleration-details summary {
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--a);
  padding: 8px 0;
  list-style: none;
}
.acceleration-details summary span {
  font-size: 12px;
  color: var(--muted);
  text-align: right;
  margin-left: auto;
}
.acceleration-details summary svg,
.acceleration-details strong {
  flex-shrink: 0;
}
.acceleration-details[open] > summary svg:last-child {
  transform: rotate(180deg);
}
.locked summary {
  font-size: 12px;
  padding: 4px 0;
}
.locked:not([open]) summary svg {
  transform: rotate(-90deg);
}
.decision-body {
  padding-bottom: 6px;
  overflow-wrap: anywhere;
}
.decision-body p {
  font-size: 12px;
  line-height: 1.65;
  margin: 4px 0;
  color: var(--muted);
}
.decision-body :is(p:first-child, .evidence) {
  color: var(--fg);
  font-weight: 550;
}
.decision-body dl {
  margin: 8px 0;
  font-size: 12px;
  background: var(--raised);
  padding: 6px 10px;
  border-radius: var(--radius-sm);
}
.decision-body dl div {
  display: flex;
  gap: 6px;
  justify-content: space-between;
  padding: 3px 0;
}
.decision-body dd {
  margin: 0;
  font-weight: 600;
  text-align: right;
}
</style>
