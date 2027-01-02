<script setup lang="ts">
import { stepRange } from '../flow/dataTimeline'
import { uiLocale, tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import type { Plan } from '../flow/checkReport'
import { megapixels } from '../flow/labels'

const props = defineProps<{
  plan: Plan
  sourceNames: string[]
  resumed: boolean
  detail: boolean
  perEpoch: boolean
  paired?: boolean
}>()
const total = computed(() => (props.perEpoch ? props.plan.examples : (props.plan.remaining_exposure ?? 0)))
const sources = computed(() =>
  (props.plan.by_source ?? []).map((s) => {
    // Older engines may include their default step count in dataset-only statistics.
    const amount = props.perEpoch ? s.per_epoch : s.remaining
    const share = Math.min(100, (100 * amount) / Math.max(1, total.value))
    return {
      ...s,
      name: props.sourceNames[s.index - 1] || s.name,
      amount,
      share,
      approximate: props.perEpoch ? s.uncertain : s.estimated,
    }
  }),
)
const shapes = computed(() => [...(props.plan.by_resolution ?? [])].sort((a, b) => b.raw - a.raw))
const approx = computed(() => sources.value.some((s) => s.estimated || s.uncertain))
const showAll = ref(false)
const showEmpty = ref(false)
const visible = computed(() => (showEmpty.value ? shapes.value.filter((b) => b.dropped > 0) : shapes.value))
const fmt = (n: number) => n.toLocaleString(uiLocale(), { maximumFractionDigits: 2 })
</script>
<template>
  <details class="usage" v-if="sources.length" :open="detail || sources.length > 1">
    <summary>
      {{
        tx(
          '数据集用量 · {0}{1}{2} 次曝光',
          perEpoch ? tx('每轮') : resumed ? tx('剩余') : tx('全程'),
          !perEpoch && plan.exposure_estimated ? tx('约 ') : ' ',
          fmt(total),
        )
      }}
    </summary>
    <div class="data-list">
      <div v-for="s in sources" :key="s.index" class="data-row">
        <div class="source-name">
          <strong :title="s.name">
            {{ s.stage_start ? stepRange(s.stage_start, s.stage_end) : s.index }} ·
            {{ s.name || tx('数据集') }}
          </strong>
          <span v-if="s.files" :class="{ skipped: !s.amount && !s.approximate }">
            {{ tx('{0}{1} 次 · {2}%', s.approximate ? tx('约 ') : '', fmt(s.amount), s.share.toFixed(1)) }}
          </span>
          <span v-else>{{ tx('仅验证') }}</span>
        </div>
        <div class="track" v-if="s.files">
          <i :style="{ width: s.share + '%' }" />
        </div>
        <div class="counts">
          <span v-if="s.files">
            {{ tx('训练 {0} {1}', s.files, paired ? tx('对') : tx('张')) }}
            <template v-if="s.variants > s.files">{{ tx('· 处理后 {0} 份', s.variants) }}</template>
            {{
              tx(
                '× {0}{1} 次',
                s.repeats,
                s.repeats_max && s.repeats_max !== s.repeats ? '～' + s.repeats_max : '',
              )
            }}
            <template v-if="!perEpoch">
              {{ tx('· 每轮{0}{1} 份', s.uncertain ? tx('约 ') : ' ', fmt(s.per_epoch)) }}
            </template>
          </span>
          <span v-if="s.validation">
            {{ tx('验证 {0} {1}', s.validation, paired ? tx('对') : tx('张')) }}
          </span>
        </div>
      </div>
    </div>
    <p>
      {{ tx('每次训练读入一份样本计一次曝光，含重复、翻转和尾批处理，排除验证集。') }}
      <template v-if="perEpoch">{{ tx('全程用量请在训练预检或「训练计划预览」中查看。') }}</template>
      <template v-else-if="resumed">{{ tx('已扣除续训前的更新。') }}</template>
    </p>
    <p v-if="approx">
      {{
        tx('带「约」的数量按分桶比例估算。混合数据集丢尾或大规模重复时，各数据集实际占比会随打乱顺序变化。')
      }}
    </p>
  </details>
  <details v-if="shapes.length" class="shape-stats" :open="detail || !!plan.dropped">
    <summary>
      {{
        plan.data_stages?.length
          ? tx('{0} 个分桶 · 各阶段各计一轮', shapes.length)
          : tx('{0} 个分桶 · 每轮使用 {1} 份', shapes.length, fmt(plan.examples))
      }}
      <template v-if="plan.dropped">{{ tx('· 跳过 {0} 份', fmt(plan.dropped)) }}</template>
    </summary>
    <label v-if="plan.dropped">
      <input type="checkbox" v-model="showEmpty" />
      {{ tx('只看丢尾分桶') }}
    </label>
    <div class="table-wrap">
      <table :aria-label="tx('每轮分桶用量')">
        <thead>
          <tr>
            <th>{{ tx('训练分辨率') }}</th>
            <th>{{ tx('重复后') }}</th>
            <th>{{ tx('使用') }}</th>
            <th>{{ tx('跳过') }}</th>
            <th>{{ tx('微批数') }}</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="b in showAll ? visible : visible.slice(0, 12)"
            :key="b.width + '-' + b.height"
            :class="{ skipped: !b.kept }"
          >
            <th scope="row">
              {{ b.width }} × {{ b.height }}
              <small>{{ megapixels(b.width, b.height) }}</small>
            </th>
            <td>{{ fmt(b.raw) }}</td>
            <td>{{ fmt(b.kept) }}</td>
            <td :class="{ skipped: b.dropped }">{{ fmt(b.dropped) }}</td>
            <td>{{ fmt(b.batches) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <button class="outline" v-if="visible.length > 12" @click="showAll = !showAll">
      {{ showAll ? tx('收起分桶') : tx('查看全部 {0} 个分桶', visible.length) }}
    </button>
    <p v-if="plan.peak_tokens">
      {{ tx('同分辨率的不同文本长度和微批容量已合并，丢尾按各自的批次规则计算。') }}
    </p>
  </details>
</template>
<style scoped>
details {
  border-top: 1px solid var(--line);
  padding: 8px 0;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
summary {
  cursor: pointer;
  color: var(--fg);
}
p {
  margin: 7px 0 0;
  font-size: 12px;
}
.data-list,
.table-wrap {
  overflow: auto;
  max-height: 235px;
  margin-top: 8px;
}
.data-row {
  padding: 8px 10px;
  background: var(--panel);
  border-inline-start: 2px solid var(--a);
}
.data-row + .data-row {
  margin-top: 4px;
}
.source-name,
.counts {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 3px 12px;
  justify-content: space-between;
}
.source-name {
  color: var(--fg);
}
.source-name strong {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.counts,
small {
  font-size: 12px;
  color: var(--muted);
}
.track {
  height: 5px;
  background: var(--raised);
  margin: 6px 0;
}
.track i {
  display: block;
  height: 100%;
  background: var(--a);
}
label {
  margin-top: 8px;
  display: inline-flex;
  gap: 6px;
  align-items: center;
}
table {
  border-collapse: collapse;
  width: 100%;
  white-space: nowrap;
  text-align: right;
}
td,
th {
  padding: 5px 8px;
  font-weight: 400;
  border-bottom: 1px solid var(--line);
}
th:first-child {
  text-align: left;
}
thead th {
  position: sticky;
  top: 0;
  background: var(--raised);
  color: var(--fg);
  font-weight: 600;
}
tbody tr:hover {
  background: var(--tint-bg);
}
.skipped {
  color: var(--warn);
  font-weight: 600;
}
button {
  margin-top: 6px;
}
</style>
