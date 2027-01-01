<script setup lang="ts">
import { uiLocale, tx, messageMap } from '../i18n/core.ts'
import { computed } from 'vue'
import type { PreviousSettings } from '../flow/trainingReport'
import { label, display } from '../flow/labels'
import { ranges } from '../flow/layers'
import { isDuration } from '../flow/duration'
import { isWarmup, warmupRatio } from '../flow/warmup'

const props = defineProps<{ previous: PreviousSettings }>()
const note = computed(() =>
  [
    props.previous.changed_model ? tx('模型文件或路径有变化') : '',
    props.previous.changed_data ? tx('数据、路径或读取方式有变化') : '',
    props.previous.changed_groups ? tx('分层训练设置有变化') : '',
    props.previous.changed_stages ? tx('训练阶段有变化，请核对本次各段的范围和时长') : '',
  ].filter(Boolean),
)
const units: Record<string, string> = messageMap({
  'training.max_steps': '步',
  'training.max_epochs': '轮',
  'training.warmup_steps': '步',
  'data.resolution': 'px',
  'data.megapixels': 'MP',
})
function modeName(k: string) {
  if (isDuration(k)) return tx('训练长度')
  if (isWarmup(k)) return tx('学习率预热')
  return tx('图像尺寸')
}
function value(k: string, v: unknown) {
  if (k === 'data.resolutions' && Array.isArray(v)) return v.join(' / ') + ' px'
  if (k === 'data.bucket_step') return v ? v + ' px' : tx('自动')
  if (isWarmup(k) && v === 0) return tx('关闭')
  if (k === warmupRatio && typeof v === 'number') return Number((v * 100).toPrecision(12)) + '%'
  if (units[k] && typeof v === 'number') return display(v) + ' ' + units[k]
  if (Array.isArray(v)) {
    if (k.endsWith('.blocks') && v.every(Number.isInteger)) return v.length ? ranges(v) : tx('全部')
    return v.join(tx('、')) || tx('未指定')
  }
  return display(v)
}
</script>
<template>
  <details class="previous">
    <summary>
      {{
        tx(
          '与上次训练比较 · {0}',
          previous.changes.length ? tx('{0} 项设置变化', previous.changes.length) : tx('主要设置相同'),
        )
      }}
      <span v-if="note.length">{{ tx('· {0} 项输入变化', note.length) }}</span>
    </summary>
    <p>
      {{ previous.name }} · {{ previous.status === 'stopped' ? tx('已停止') : tx('已完成') }} ·
      {{ new Date(previous.updated * 1000).toLocaleString(uiLocale()) }} · {{ previous.id.slice(0, 8) }}
    </p>
    <p v-if="note.length" class="warning">{{ note.join('，') }}。</p>
    <div class="previous-table" v-if="previous.changes.length">
      <table :aria-label="tx('与上次训练比较')">
        <thead>
          <tr>
            <th>{{ tx('参数') }}</th>
            <th>{{ tx('上次') }}</th>
            <th>{{ tx('本次') }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="d in previous.changes" :key="d.key">
            <th scope="row" :title="d.key">
              {{ d.before_key ? modeName(d.key) : label(d.key) }}
            </th>
            <td>{{ value(d.before_key ?? d.key, d.before) }}</td>
            <td>{{ value(d.key, d.after) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>
      {{
        tx('取同底模类型、微调算法和设备类型下最近有更新记录的任务。仅比较主要训练设置，耗时预估另行匹配。')
      }}
    </p>
  </details>
</template>
<style scoped>
.previous {
  margin: 6px 0;
  border-bottom: 1px solid var(--line);
  color: var(--muted);
  font-size: 13px;
  line-height: 1.55;
}
summary {
  cursor: pointer;
  padding: 8px 0;
  color: var(--fg);
}
p {
  margin: 6px 0;
  overflow-wrap: anywhere;
  font-size: 12px;
}
.warning {
  color: var(--warn);
}
.previous-table {
  overflow: auto;
  max-height: 248px;
}
table {
  width: 100%;
  table-layout: fixed;
  border-collapse: collapse;
  text-align: left;
  font-variant-numeric: tabular-nums;
}
th,
td {
  padding: 5px 8px;
  border-bottom: 1px solid var(--line);
  font-weight: 400;
  overflow-wrap: anywhere;
}
th:first-child {
  width: 39%;
}
thead th {
  position: sticky;
  top: 0;
  background: var(--raised);
  font-weight: 600;
  color: var(--fg);
}
td:last-child {
  color: var(--a);
  font-weight: 600;
}
</style>
