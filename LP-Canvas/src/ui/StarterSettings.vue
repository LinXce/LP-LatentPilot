<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import type { StarterOptions, StarterPlan } from '../flow/starterPlan'
import ModeButtons from './ModeButtons.vue'

const props = defineProps<{ plan: StarterPlan }>()
defineEmits<{ change: [patch: StarterOptions] }>()
const tip = computed(() => {
  const plan = props.plan
  if (plan.direction) return plan.direction.hint
  if (!plan.policy) return tx('在「训练加速」节点中核对计算和显存设置。')
  if (plan.policy === 'speed') return tx('显存足够时优先免重算，实际方案见预检。')
  if (plan.policy === 'memory') return tx('优先减少缓存和预取，保留原分辨率和批次。')
  if (plan.base === 'anima') return tx('准备好 Anima 权重，并核对 Qwen 和 T5 两套分词器。')
  if (plan.base === 'krea2') return tx('请选择 Krea 2 RAW 或兼容的 INT8 权重。')
  return tx('预检会按设备和显存余量选择加速方式。')
})
</script>
<template>
  <div class="starter-settings">
    <dl>
      <dt>{{ tx('训练范围') }}</dt>
      <dd>
        <span>{{ plan.scope }}</span>
        <span>{{ plan.rank }}</span>
      </dd>
      <dt>{{ tx('优化器') }}</dt>
      <dd>
        <span>{{ plan.optimizer }}</span>
        <span>{{ tx('学习率 {0}', plan.rate) }}</span>
        <span v-if="plan.warmup">{{ plan.warmup }}</span>
      </dd>
      <dt>{{ tx('计算模式') }}</dt>
      <dd>{{ plan.compute }}</dd>
      <template v-if="plan.samplingOff">
        <dt>{{ tx('采样出图') }}</dt>
        <dd>{{ tx('默认关闭，已填正负提示词') }}</dd>
      </template>
    </dl>
    <div v-if="plan.direction && plan.directions.length > 1" class="setting">
      <span>{{ tx('训练来源') }}</span>
      <ModeButtons
        :title="tx('模板训练来源')"
        :active="plan.direction.key"
        :choices="plan.directions"
        @choose="$emit('change', { direction: $event })"
      />
    </div>
    <div v-if="plan.policy && plan.modes.length > 1" class="setting">
      <span>{{ tx('加速策略') }}</span>
      <ModeButtons
        :title="tx('模板加速策略')"
        :active="plan.policy"
        :choices="plan.modes"
        @choose="$emit('change', { policy: $event })"
      />
    </div>
    <small aria-live="polite">{{ tip }}</small>
  </div>
</template>
<style scoped>
.starter-settings {
  --label: 78px;
  display: grid;
  gap: 7px;
  font-size: 13px;
  min-width: 0;
}
.starter-settings:lang(en) {
  --label: 114px;
}
.starter-settings:lang(en) dd span + span {
  margin-inline-start: 8px;
  padding-inline-start: 8px;
}
dl {
  display: grid;
  grid-template-columns: var(--label) minmax(0, 1fr);
  gap: 5px 0;
  padding: 0 0 10px;
  margin: 0 0 3px;
  border-bottom: 1px solid var(--line);
}
dt,
.setting > span,
small {
  color: var(--muted);
}
dd,
.setting {
  margin: 0;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  row-gap: 4px;
}
dd span + span {
  padding-inline-start: 12px;
  margin-inline-start: 12px;
  border-inline-start: 1px solid var(--border);
}
.setting > span {
  flex: 0 0 var(--label);
}
.setting :deep(.parameter-mode button) {
  min-height: 28px;
}
small {
  font-size: 12px;
  line-height: 1.55;
  overflow-wrap: anywhere;
}
@media (max-width: 820px) {
  .starter-settings {
    --label: 68px;
  }
  dd span + span {
    padding-inline-start: 0;
    margin-inline-start: 0;
    border: 0;
  }
  dd {
    column-gap: 10px;
  }
  .setting :deep(.parameter-mode) {
    flex: 1;
  }
  .setting :deep(.parameter-mode button) {
    font-size: 12px;
    padding-inline: 4px;
    flex: 1 0 auto;
  }
}
@media (max-width: 430px) {
  .setting > span {
    flex-basis: 100%;
  }
  .setting :deep(.parameter-mode) {
    flex-wrap: wrap;
  }
}
</style>
