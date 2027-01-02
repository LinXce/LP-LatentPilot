<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch } from 'vue'
import { RefreshCw } from '@lucide/vue'
import { online } from '../client'
import { doc } from '../flow/editor'
import { branchIndex } from '../flow/branches'
import { comparisonNode } from './state'
import { metricLabels, type Metric } from './curves'
import { comparisonIssues, parameterRows, summary, type Experiment } from './experiments'
import Modal from '../ui/Modal.vue'
import SparkChart from './SparkChart.vue'
import ExperimentChoice from './ExperimentChoice.vue'
const tasks = computed(() => {
  const index = branchIndex(doc.value)
  return (index.incoming.get(comparisonNode.value) ?? [])
    .map((e) => index.byId.get(e.source))
    .filter((n) => !!n)
    .filter((n) => n.kind === 'train')
})
const a = shallowRef<Experiment>(),
  b = shallowRef<Experiment>()
const refresh = ref(0),
  metric = ref<Metric>('loss'),
  all = ref(false)
const chart = ref<InstanceType<typeof SparkChart>>()
const metrics = computed(() =>
  metricLabels(undefined, a.value?.points ?? [], b.value?.points ?? [], chart.value?.priorMetrics ?? []),
)
watch(metrics, (labels) => {
  if (!labels[metric.value]) metric.value = 'loss'
})
const issues = computed(() => (a.value && b.value ? comparisonIssues(a.value, b.value) : []))
const params = computed(() => (a.value && b.value ? parameterRows(a.value.snapshot, b.value.snapshot) : []))
const different = computed(() => params.value.filter((r) => r.diff))
const stats = computed(() => {
  if (!a.value || !b.value) return []
  const x = summary(a.value),
    y = summary(b.value)
  return x.map(([name, v], i) => [name, v, y[i][1]])
})
</script>
<template>
  <Modal :title="tx('实验对比')" class="compare-runs" @close="comparisonNode = ''">
    <template #heading>
      <button :title="tx('刷新对比数据')" @click="refresh++">
        <RefreshCw :size="15" />
        {{ tx('刷新') }}
      </button>
    </template>
    <p v-if="!online">{{ tx('连接本地训练服务后，可读取实验记录。') }}</p>
    <template v-else>
      <div class="choices">
        <ExperimentChoice
          :tasks="tasks"
          :workflow="doc.id"
          :lane="0"
          :refresh="refresh"
          @change="a = $event"
        />
        <ExperimentChoice
          :tasks="tasks"
          :workflow="doc.id"
          :lane="1"
          :refresh="refresh"
          @change="b = $event"
        />
      </div>
      <template v-if="a && b">
        <p v-if="issues.length" class="differences">{{ issues.join('。') }}。</p>
        <div class="flex-row metric">
          <select :aria-label="tx('对比指标')" v-model="metric">
            <option v-for="(name, key) in metrics" :key="key" :value="key">{{ name }}</option>
          </select>
          <small>{{ tx('按步数对齐 · 每个指标最多显示最近 1000 个点') }}</small>
          <small v-if="!a.points.length || !b.points.length">{{ tx('至少一侧尚无更新') }}</small>
        </div>
        <SparkChart
          ref="chart"
          :run="a.row.id"
          :other-run="b.row.id"
          :points="a.points"
          :overlay="b.points"
          :metric="metric"
        />
        <table class="metric-comparison">
          <thead>
            <tr>
              <th>{{ tx('记录') }}</th>
              <th>A · {{ a.row.id.slice(0, 8) }}</th>
              <th>B · {{ b.row.id.slice(0, 8) }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="[key, x, y] in stats" :key="key">
              <td>{{ key }}</td>
              <td>{{ x }}</td>
              <td>{{ y }}</td>
            </tr>
          </tbody>
        </table>
        <div class="param-head flex-row">
          <strong>{{ tx('提交参数 · {0} 项差异', different.length) }}</strong>
          <label>
            <input type="checkbox" v-model="all" />
            {{ tx('显示相同参数') }}
          </label>
        </div>
        <table class="parameter-comparison" v-if="all || different.length">
          <thead>
            <tr>
              <th>{{ tx('参数') }}</th>
              <th>A</th>
              <th>B</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in all ? params : different" :key="row.key" :class="{ changed: row.diff }">
              <td>
                {{ row.title }}
                <small v-if="row.title !== row.key">{{ row.key }}</small>
              </td>
              <td>{{ row.left }}</td>
              <td>{{ row.right }}</td>
            </tr>
          </tbody>
        </table>
        <p>{{ tx('取自实际提交的配置。已略去输出命名、输出位置与缓存目录，路径仅显示末级名称。') }}</p>
      </template>
      <p v-else>
        {{ tx('选择两个运行记录。连接训练任务的「指标」端口可按分支筛选，也可以从全部历史任务中选择。') }}
      </p>
    </template>
  </Modal>
</template>
<style scoped>
.compare-runs {
  width: min(94vw, 940px);
}
.choices {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  margin-bottom: 14px;
}
.compare-runs .differences {
  padding: 7px 12px;
  background: var(--warn-bg);
  color: var(--warn);
  border-radius: var(--radius);
}
.metric {
  gap: 12px;
  flex-wrap: wrap;
  margin: 12px 0 6px;
}
.metric select {
  padding: 5px 8px;
  font-size: 13px;
}
small {
  color: var(--muted);
  font-size: 12px;
  display: block;
}
.spark {
  height: 166px;
  margin: 0 0 10px;
}
table {
  table-layout: fixed;
  width: 100%;
  font-size: 13px;
  border-collapse: collapse;
}
td,
th {
  padding: 5px 10px;
  border-bottom: 1px solid var(--line);
  text-align: left;
  overflow-wrap: anywhere;
}
th {
  background: var(--raised);
  font-weight: 550;
}
td:first-child {
  color: var(--muted);
}
td:not(:first-child) {
  font-family: var(--mono);
}
th:nth-child(2),
.changed td:nth-child(2) {
  color: var(--a);
}
th:nth-child(3),
.changed td:nth-child(3) {
  color: var(--warn);
}
.param-head {
  margin: 20px 0 8px;
  justify-content: space-between;
  flex-wrap: wrap;
}
label {
  display: flex;
  align-items: center;
  font-size: 12px;
  gap: 5px;
}
@media (max-width: 640px) {
  .choices {
    grid-template-columns: minmax(0, 1fr);
    gap: 8px;
  }
  td,
  th {
    padding: 4px;
  }
}
</style>
