<script lang="ts">
import { preference } from '../theme'

const [rateMode, setRate] = preference('metrics-rate', (v) =>
  v === 'mean' || v === 'current' ? v : 'auto',
)
const [meanLoss, setLoss] = preference('metrics-mean-loss', (v) => v === 'true')
const [estimate, setEstimate] = preference('metrics-estimate', (v) => v === 'true')
const [updateTime, setUpdateTime] = preference('metrics-update-time', (v) => v === 'true')
</script>
<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { ArrowLeftRight } from '@lucide/vue'
import { tx } from '../i18n/core.ts'
import { watchVisibility } from '../visibility'
import { duration, finished, speed, type Run } from './protocol'
import { readouts } from './readouts'

const props = defineProps<{ run: Run }>()
const ended = computed(() => finished(props.run.status))
const now = ref(Date.now() / 1000)
// Tick only while the visible facts row needs a live clock. Never poll the engine.
watch(
  () => props.run.status === 'running' && props.run.stage === 'train',
  (running, _, cleanup) => {
    if (!running) return
    let interval: number | undefined
    const tick = () => {
      now.value = Date.now() / 1000
    }
    const stop = watchVisibility((visible) => {
      window.clearInterval(interval)
      if (visible) {
        tick()
        interval = window.setInterval(tick, 1000)
      }
    })
    cleanup(() => {
      stop()
      window.clearInterval(interval)
    })
  },
  { immediate: true },
)

const facts = computed(() => readouts(props.run, now.value))
const toggles = computed(() => {
  const f = facts.value
  const done = ended.value
  const paused = props.run.status === 'running' && props.run.live?.paused
  const mean = rateMode.value === 'auto' ? done && !!f.averageSpeed : rateMode.value === 'mean'
  const alternate = done ? updateTime.value : estimate.value
  const rateLabel = done ? tx('末次速度') : tx('当前速度')
  const lossLabel = done ? tx('末次损失') : tx('当前损失')
  const timeLabel = done ? tx('更新用时') : tx('预计用时')
  const loss = meanLoss.value ? f.averageLoss : f.currentLoss
  return [
    {
      key: 'speed',
      label: mean ? tx('平均速度') : rateLabel,
      next: mean ? rateLabel : tx('平均速度'),
      hint: mean
        ? tx('本次更新步数除以累计更新用时，不含加载、采样和保存。')
        : tx('与训练日志一致，按最近最多 20 步的总用时计算。'),
      value: mean ? (f.averageSpeed ?? '—') : paused ? tx('已暂停') : speed(f.currentSpeed),
      toggle: () => setRate(mean ? 'current' : 'mean'),
    },
    {
      key: 'time',
      label: alternate ? timeLabel : tx('已用时'),
      next: alternate ? tx('已用时') : timeLabel,
      hint: !alternate
        ? tx('从本次训练初始化开始计时，不含排队和数据编码。')
        : done
          ? tx('仅统计本次参数更新耗时。')
          : tx('预计总用时为已用时加剩余更新用时，未计入后续采样、验证和保存。'),
      value: duration(!alternate ? f.elapsed : done ? f.updateSeconds : f.estimated),
      toggle: () => (done ? setUpdateTime(!alternate) : setEstimate(!alternate)),
    },
    {
      key: 'loss',
      label: meanLoss.value ? tx('平均损失') : lossLabel,
      next: meanLoss.value ? lossLabel : tx('平均损失'),
      hint: meanLoss.value
        ? tx('本次全部更新步的训练损失算术平均值，不含验证和续训前的记录。')
        : tx('最近一次参数更新的训练损失。'),
      value: loss != null && Number.isFinite(loss) ? loss.toPrecision(5) : '—',
      toggle: () => setLoss(!meanLoss.value),
    },
  ]
})
</script>
<template>
  <div class="facts">
    <div>
      {{ tx('训练轮次') }}
      <b>{{ facts.epoch ?? '—' }} / {{ run.plan.total_epochs || '—' }}</b>
    </div>
    <div class="steps">
      {{ tx('更新步数') }}
      <b>{{ facts.step || '—' }} / {{ run.plan.total_steps || '—' }}</b>
    </div>
    <button
      v-for="item in toggles"
      :key="item.key"
      type="button"
      :data-metric="item.key"
      :title="item.hint + ' ' + tx('切换到{0}', item.next)"
      :aria-label="tx('{0} {1}，切换到{2}', item.label, item.value, item.next)"
      @click="item.toggle"
    >
      <span>
        {{ item.label }}
        <ArrowLeftRight :size="13" aria-hidden="true" />
      </span>
      <b>{{ item.value }}</b>
    </button>
    <div>
      {{ tx('学习率') }}
      <b>{{ facts.lr?.toPrecision(4) ?? '—' }}</b>
    </div>
  </div>
</template>
<style scoped>
.facts {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  font-size: 12px;
  gap: 8px 16px;
  padding: 4px 0;
  font-variant-numeric: tabular-nums lining-nums;
}
.facts > * {
  min-width: 0;
  line-height: 1.4;
}
.facts b {
  display: block;
  margin-top: 4px;
  font-size: 16px;
  line-height: 1.3;
  overflow-wrap: anywhere;
  color: var(--fg);
  font-weight: 550;
}
.facts .steps b {
  color: var(--a);
}
.facts button {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  font-size: inherit;
  text-align: start;
  gap: 0;
  padding: 3px 0;
  margin: -3px 0;
  color: inherit;
  border: none;
  background: transparent;
  white-space: normal;
}
.facts button span {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  max-width: 100%;
  border-bottom: 1px dashed var(--line);
}
.facts button svg {
  color: var(--a);
  flex-shrink: 0;
}
.facts button:is(:hover, :focus-visible) {
  background: var(--active);
  color: var(--a);
}
.facts button:is(:hover, :focus-visible) span {
  border-color: currentColor;
}
@media (max-width: 990px) {
  .facts {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
  .facts b {
    font-size: 13px;
  }
}
@media (max-width: 560px) {
  .facts {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 9px 12px;
  }
}
</style>
