<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch } from 'vue'
import { api } from '../http'
import type { Progress, GradientReport } from './protocol'
import type { Traces } from './traces'
const props = defineProps<{ traces: Traces; run: string }>()
const open = ref(false),
  step = ref(0),
  error = ref('')
const reports = computed(() => props.traces.gradients)
const data = shallowRef<GradientReport>()
const recent = new Map<number, GradientReport>()
watch(reports, (rows) => {
  if (step.value && !rows.some((p) => p.step === step.value)) step.value = 0
})
const point = computed(() =>
  step.value ? reports.value.find((p) => p.step === step.value) : reports.value.at(-1),
)
watch([point, open], async ([record, show], _, onCleanup) => {
  error.value = ''
  data.value = undefined
  if (!show || !record) return
  const seq = record.seq
  if (props.traces.latest?.step === record.step && props.traces.latest.gradients) {
    data.value = props.traces.latest.gradients
    return
  }
  if (!seq) {
    error.value = tx('此记录没有事件序号')
    return
  }
  if (recent.has(seq)) {
    data.value = recent.get(seq)
    return
  }
  const cancel = new AbortController()
  onCleanup(() => cancel.abort())
  try {
    const page = await api<{ events: Progress[] }>(
      '/runs/' + encodeURIComponent(props.run) + '/events?limit=1&before=' + (seq + 1),
      undefined,
      true,
      AbortSignal.any([cancel.signal, AbortSignal.timeout(15000)]),
    )
    if (cancel.signal.aborted) return
    const row = page.events[0]
    if (row?.seq !== seq || row.step !== record.step || !row.gradients)
      throw Error(tx('未找到对应的梯度记录'))
    if (recent.size >= 8) recent.delete(recent.keys().next().value!)
    recent.set(seq, row.gradients)
    data.value = row.gradients
  } catch (e) {
    if (!cancel.signal.aborted) error.value = String(e)
  }
})
const number = (value: number) => (value === 0 ? '0' : value.toPrecision(5))
</script>
<template>
  <details
    class="gradient-details"
    v-if="point"
    @toggle="open = ($event.target as HTMLDetailsElement).open"
  >
    <summary>{{ tx('分层梯度 · 第 {0} 步 · {1} 组', point?.step, point.gradient_layers) }}</summary>
    <template v-if="open">
      <div class="flex-row">
        <select v-model="step" :aria-label="tx('梯度记录步')">
          <option :value="0">{{ tx('跟随最新记录') }}</option>
          <option v-for="p in reports" :value="p.step" :key="p.step">{{ tx('第 {0} 步', p.step) }}</option>
        </select>
        <span>{{ tx('梯度取自裁剪前。变化量为更新后与更新前的权重 L2 范数之差。') }}</span>
      </div>
      <p v-if="error" class="error">{{ error }}</p>
      <p v-else-if="!data" role="status">{{ tx('正在读取第 {0} 步…', point.step) }}</p>
      <div v-else class="split-metrics">
        <table>
          <thead>
            <tr>
              <th>{{ tx('训练层') }}</th>
              <th>{{ tx('梯度 L2') }}</th>
              <th>{{ tx('权重 L2') }}</th>
              <th>{{ tx('变化量') }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in data.layers" :key="row.layer">
              <td>{{ row.layer === -1 ? tx('共享调制') : row.layer }}</td>
              <td>{{ number(row.grad) }}</td>
              <td>{{ number(row.weight) }}</td>
              <td>{{ row.change > 0 ? '+' : '' }}{{ number(row.change) }}</td>
            </tr>
          </tbody>
        </table>
        <section v-if="data.channels.length">
          <table>
            <thead>
              <tr>
                <th>{{ tx('LoRA Down 投影') }}</th>
                <th>{{ tx('通道') }}</th>
                <th>{{ tx('梯度 L2') }}</th>
                <th>{{ tx('相对 RMS') }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in data.channels" :key="row.projection">
                <td>{{ row.projection }}</td>
                <td>{{ row.channel }}</td>
                <td>{{ number(row.norm) }}</td>
                <td>{{ row.ratio.toFixed(2) }} ×</td>
              </tr>
            </tbody>
          </table>
          <p>{{ tx('每个投影取一个输入通道，按梯度范数与该投影各列梯度范数的均方根之比排序。') }}</p>
        </section>
      </div>
    </template>
  </details>
</template>
<style scoped>
.gradient-details {
  font-size: 12px;
  border-top: 1px solid var(--line);
  padding: 8px 0;
}
summary {
  color: var(--a);
  cursor: pointer;
  width: fit-content;
}
.flex-row {
  margin: 8px 0;
}
select {
  padding: 4px;
}
.split-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 355px), 1fr));
  align-items: start;
  gap: 16px;
  overflow: auto;
}
table {
  font-family: var(--mono);
  border-collapse: collapse;
  width: 100%;
  color: var(--fg);
  white-space: nowrap;
}
td,
th {
  text-align: right;
  padding: 5px;
  border-bottom: 1px solid var(--line);
}
td:first-child,
th:first-child {
  text-align: left;
}
th {
  font-weight: 500;
  color: var(--muted);
  font-family: var(--sans);
  background: var(--raised);
}
</style>
