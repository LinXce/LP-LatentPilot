<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch, defineAsyncComponent } from 'vue'
import { Pin, Search } from '@lucide/vue'
import { comparisonIssues, parameterRows, summary, type Experiment } from './experiments'
import { requestSnapshot } from './history'
import { finished, type Run, type Snapshot } from './protocol'
import { errorMessage } from '../format'
import { traces } from './state'

const props = defineProps<{ run: Run }>()
const baseline = defineModel<Experiment>('baseline')
const ReusePanel = defineAsyncComponent(() => import('./ReusePanel.vue'))
const reuse = shallowRef<Experiment>()
const comparison = ref<HTMLElement>()
function toggleReuse(item: Experiment) {
  reuse.value = reuse.value === item ? undefined : item
  if (reuse.value) comparison.value?.scrollTo(0, 0)
}
watch(baseline, () => {
  reuse.value = undefined
})
const info = shallowRef<Snapshot>()
const error = ref('')
const revision = ref(0)
const search = ref('')
const showAll = ref(false)
const ready = computed(() => finished(props.run.status) && props.run.status !== 'canceled')
const current = computed<Experiment | undefined>(() =>
  info.value && ready.value
    ? {
        row: props.run,
        snapshot: info.value,
        points: [],
        validation: traces.value.validation.slice(-1),
      }
    : undefined,
)
const other = computed(() => (baseline.value?.row.id !== props.run.id ? current.value : undefined))
// A bulk deletion can remove the pinned run while another one is displayed.
watch(baseline, (value) => {
  if (!value && current.value) baseline.value = current.value
})
watch(
  [ready, revision],
  async ([canLoad], _, cleanup) => {
    if (!canLoad) return
    const cancel = new AbortController()
    cleanup(() => cancel.abort())
    error.value = ''
    try {
      const snap = await requestSnapshot(
        props.run.id,
        AbortSignal.any([cancel.signal, AbortSignal.timeout(15000)]),
      )
      if (cancel.signal.aborted) return
      info.value = snap
      if (!baseline.value) baseline.value = current.value
    } catch (e) {
      if (!cancel.signal.aborted) error.value = errorMessage(e)
    }
  },
  { immediate: true },
)
const pair = computed(() => {
  if (!other.value || !baseline.value) return
  const a = baseline.value,
    b = other.value
  const values = summary(b)
  const params = parameterRows(a.snapshot, b.snapshot)
  return {
    stats: summary(a)
      .map(([label, x], i) => [label, x, values[i][1]])
      .filter(([, x, y]) => x !== '—' || y !== '—'),
    params,
    differences: params.filter((p) => p.diff).length,
    issues: comparisonIssues(a, b),
  }
})
const rows = computed(() => {
  const word = search.value.trim().toLowerCase()
  return pair.value?.params.filter(
    (p) =>
      (p.diff || showAll.value) &&
      (!word || [p.key, p.title, p.left, p.right].join(' ').toLowerCase().includes(word)),
  )
})
const name = (item: Experiment) => item.row.name + ' · ' + item.row.id.slice(0, 7)
</script>
<template>
  <section ref="comparison" class="scroll run-compare" :aria-label="tx('训练记录对比')">
    <header>
      <strong>
        <Pin :size="14" />
        A · {{ baseline ? name(baseline) : tx('待选择') }}
      </strong>
      <span v-if="other">B · {{ name(other) }}</span>
      <button
        v-if="baseline"
        class="outline"
        :aria-expanded="reuse === baseline"
        @click="toggleReuse(baseline)"
      >
        {{ tx('复用 A 参数') }}
      </button>
      <button v-if="other" class="outline" :aria-expanded="reuse === other" @click="toggleReuse(other)">
        {{ tx('复用 B 参数') }}
      </button>
      <button v-if="other && baseline" class="outline" @click="baseline = current">
        {{ tx('将当前任务设为 A') }}
      </button>
    </header>
    <ReusePanel
      v-if="reuse"
      :key="reuse.row.id"
      :source="name(reuse)"
      :record="reuse.snapshot"
      @close="reuse = undefined"
    />
    <p v-if="error" class="error">
      {{ error }}
      <button @click="revision++">{{ tx('重新读取') }}</button>
    </p>
    <p v-else-if="!ready">{{ tx('请从左侧历史或收藏中选择已结束且未取消的训练。') }}</p>
    <p v-else-if="!current">{{ tx('正在读取任务快照…') }}</p>
    <p v-else-if="!pair">
      {{ tx('已固定当前记录为 A。点击左侧另一条已结束的训练作为 B，查看吞吐、显存和生效参数差异。') }}
    </p>
    <template v-else>
      <p v-if="pair.issues.length" class="warning">{{ pair.issues.join('。') }}。</p>
      <table>
        <thead>
          <tr>
            <th>{{ tx('训练指标') }}</th>
            <th>A</th>
            <th>B</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="[key, x, y] in pair.stats" :key="key">
            <td>{{ key }}</td>
            <td>{{ x }}</td>
            <td>{{ y }}</td>
          </tr>
        </tbody>
      </table>
      <p>{{ tx('均速和吞吐按实际更新用时计算，保存和采样单独计时。缺失的测量显示为 —。') }}</p>
      <div class="compare-settings">
        <strong>{{ tx('生效参数 · {0} 项差异', pair.differences) }}</strong>
        <label>
          <input type="checkbox" v-model="showAll" />
          {{ tx('显示相同参数') }}
        </label>
        <label>
          <Search :size="14" />
          <input
            type="search"
            v-model="search"
            :aria-label="tx('搜索对比参数')"
            :placeholder="tx('参数名或值')"
          />
        </label>
      </div>
      <table v-if="rows?.length" class="compare-fields">
        <thead>
          <tr>
            <th>{{ tx('参数') }}</th>
            <th>A</th>
            <th>B</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in rows" :key="row.key" :class="{ changed: row.diff }">
            <td>
              {{ row.title }}
              <small v-if="row.key !== row.title">{{ row.key }}</small>
            </td>
            <td>{{ row.left }}</td>
            <td>{{ row.right }}</td>
          </tr>
        </tbody>
      </table>
      <p v-else>{{ search ? tx('没有匹配的参数') : tx('两次训练的参数相同。') }}</p>
    </template>
  </section>
</template>
<style scoped>
.run-compare {
  font-size: 13px;
  padding: 0 6px 12px 0;
  min-height: 0;
  overflow-y: auto;
}
header,
.compare-settings,
label,
strong {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
header,
.compare-settings {
  gap: 14px;
  padding: 10px 0;
}
header {
  position: sticky;
  top: 0;
  background: var(--surface);
  border-bottom: 1px solid var(--line);
  z-index: 2;
}
header strong {
  color: var(--a);
}
header span,
header strong {
  overflow-wrap: anywhere;
}
button {
  font-size: 12px;
  margin-left: auto;
}
table {
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
  font-variant-numeric: tabular-nums;
}
td,
th {
  padding: 7px 10px;
  border-bottom: 1px solid var(--line);
  text-align: left;
  overflow-wrap: anywhere;
}
th {
  background: var(--panel);
}
tr.changed td:first-child {
  color: var(--a);
  border-left: 2px solid var(--a);
}
.compare-fields small {
  display: block;
  white-space: normal;
}
p {
  font-size: 12px;
  line-height: 1.6;
  color: var(--sub);
}
</style>
