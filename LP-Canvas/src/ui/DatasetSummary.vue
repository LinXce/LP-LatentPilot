<script setup lang="ts">
import { epochRange, stepRange } from '../flow/dataTimeline'
import { tx } from '../i18n/core'
import { display } from '../flow/labels'
import type { Check } from '../flow/checkReport'
import type { checkedDatasets } from '../flow/checkedDatasets'

defineProps<{ info: Check; rows: ReturnType<typeof checkedDatasets>['rows'] }>()
</script>

<template>
  <section class="dataset-summary">
    <template v-if="rows.length">
      <strong>{{ tx('数据集排布') }}</strong>
      <div class="stage-grid">
        <div v-for="row in rows" :key="row.lastEpoch ?? row.start">
          <b :class="{ epochs: row.firstEpoch }">
            <template v-if="row.firstEpoch">{{ epochRange(row.firstEpoch, row.lastEpoch) }}</template>
            <span v-if="row.end">{{ stepRange(row.start, row.end) }}</span>
          </b>
          <span :title="row.names">{{ row.names }}</span>
          <span :title="row.size + ' · ' + row.buckets">
            {{ row.size }}
            <small>{{ row.buckets }}</small>
          </span>
          <small v-if="row.per">{{ tx('{0} 步 / 轮', row.per) }}</small>
        </div>
      </div>
      <small>{{ tx('跨阶段不混批。未跑完的一轮在阶段结束时结算，下一步开始新一轮。') }}</small>
    </template>
    <details v-if="info.dataset?.caption_formats">
      <summary>
        <b>{{ tx('文本标签识别') }}</b>
        <span v-for="(count, mode) in info.dataset.caption_formats" :key="mode">
          {{ display(mode) }} × {{ count }}
        </span>
      </summary>
      <div class="captions" v-for="(sample, mode) in info.dataset.caption_examples" :key="mode">
        <strong>{{ display(mode) }} · {{ sample.name }}</strong>
        <small v-if="mode === 'variants' && sample.prompts.length > 1">
          {{ tx('训练时等概率选一条，验证时使用第一条。') }}
        </small>
        <p v-for="(prompt, i) in sample.prompts" :key="i" dir="auto">{{ prompt }}</p>
      </div>
    </details>
  </section>
</template>

<style scoped>
.dataset-summary {
  container-type: inline-size;
  display: grid;
  gap: 9px;
  grid-template-columns: minmax(0, 1fr);
  margin-block: 12px;
}
.stage-grid {
  max-height: 220px;
  overflow: auto;
  border: 1px solid var(--line);
}
.stage-grid > div {
  display: grid;
  grid-template-columns: 26% minmax(0, 1fr) 22% 15%;
  gap: 12px;
  padding: 10px;
  align-items: center;
}
.stage-grid > div + div {
  border-top: 1px solid var(--line);
}
.stage-grid > div:nth-child(odd),
.captions p {
  background: var(--raised);
}
.stage-grid b {
  display: grid;
  gap: 3px;
  color: var(--a);
  overflow-wrap: anywhere;
}
.stage-grid b > span {
  white-space: normal;
}
.stage-grid b.epochs > span {
  color: var(--muted);
  font-weight: 400;
}
@container (max-width: 510px) {
  .stage-grid > div {
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    row-gap: 5px;
  }
}
.stage-grid span small {
  display: block;
  font-size: 11px;
}
.stage-grid span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
summary {
  cursor: pointer;
}
summary span {
  display: inline-block;
  margin: 4px 0 4px 8px;
  padding: 4px 7px;
  background: var(--active);
  color: var(--a);
}
.captions {
  margin: 12px 0 0;
  overflow-wrap: anywhere;
}
.captions small {
  margin-left: 9px;
}
.captions p {
  padding: 8px;
  white-space: pre-wrap;
  margin: 4px 0;
}
small {
  color: var(--muted);
}
</style>
