<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import DataUsage from './DataUsage.vue'
import type { Check } from '../flow/checkReport'
const props = defineProps<{ info: Check; sourceNames: string[] }>()
const plan = computed(() => props.info.plan)
const unit = computed(() =>
  props.info.dataset?.slider_mode === 'paired'
    ? tx('对')
    : props.info.dataset?.slider_mode === 'text'
      ? tx('份噪声')
      : tx('张'),
)
const stats = computed(() => {
  const v = props.info.token_stats
  return v && !('unavailable' in v) ? v : undefined
})
const detail = computed(() => props.info.scope !== 'train')
const speed = ref(1)
const remaining = computed(() => Math.max(0, (plan.value?.total_steps ?? 0) - (props.info.start_step ?? 0)))
const estimate = computed(() => {
  if (!Number.isFinite(speed.value) || speed.value <= 0 || !Number.isFinite(remaining.value / speed.value))
    return tx('请输入正数')
  const sec = Math.ceil(remaining.value / speed.value)
  const h = Math.floor(sec / 3600),
    m = Math.floor((sec % 3600) / 60)
  return (
    (h ? tx('{0} 小时 ', h) : '') +
    (m ? tx('{0} 分 ', m) : '') +
    (sec % 60 || (!m && !h) ? tx('{0} 秒', sec % 60) : '')
  )
})
</script>
<template>
  <section class="batch-report">
    <p class="note" v-if="info.plan_pending">{{ info.plan_pending }}</p>
    <details v-if="info.dataset?.resolutions?.length">
      <summary>{{ tx('原始分辨率 · {0} 种', info.dataset.resolution_count) }}</summary>
      <div class="res-list">
        <span v-for="s in info.dataset.resolutions" :key="s.width + '-' + s.height">
          {{ tx('{0} × {1}　{2} 张', s.width, s.height, s.files) }}
        </span>
      </div>
      <p v-if="(info.dataset.resolution_count ?? 0) > 50">{{ tx('按文件数显示前 50 种分辨率。') }}</p>
    </details>
    <DataUsage
      v-if="plan?.by_source && info.dataset?.slider_mode !== 'text'"
      :paired="info.dataset?.slider_mode === 'paired'"
      :key="info.id"
      :plan="plan"
      :source-names="sourceNames"
      :resumed="!!info.start_step"
      :per-epoch="info.scope === 'statistics' && !plan.data_stages?.length"
      :detail="detail"
    />
    <details v-if="stats" :open="detail" class="token-stats">
      <summary>
        {{ info.dataset?.slider_mode === 'text' ? tx('提示词') : tx('文本标签') }} Token ·
        <template v-if="stats.source_maximum != null">T5</template>
        {{ tx('中位数 {0}　P95 {1}　最长 {2}', stats.median, stats.p95, stats.maximum) }}
        <template v-if="stats.source_maximum != null">
          {{ tx('· Qwen3 最长 {0}', stats.source_maximum) }}
        </template>
      </summary>
      <p>
        <template v-if="stats.source_maximum != null">{{ tx('T5 含结束符') }}</template>
        <template v-else-if="stats.template_suffix">
          {{ tx('含 {0} 个模板后缀 Token，已排除系统前缀', stats.template_suffix) }}
        </template>
        <template v-else>{{ tx('含聊天模板') }}</template>
        {{
          tx('· 最短 {0} · 平均 {1} · 上限 {2}', stats.minimum, stats.average, stats.limit || tx('不限制'))
        }}
        <template v-if="stats.empty">{{ tx('· 空提示 {0}', stats.empty) }}</template>
      </p>
      <p v-if="stats.context_floor">
        {{
          tx(
            '两套分词结果分别检查上限。下图统计 T5 的实际长度，每个样本的批次预算至少计入 {0} 个文本 Token。',
            stats.context_floor,
          )
        }}
      </p>
      <div class="bar-row" v-for="b in stats.bins" :key="b.to">
        <span>{{ b.from }}–{{ b.to }}</span>
        <div><i :style="{ width: (100 * b.files) / stats.count + '%' }"></i></div>
        <b>{{ b.files }} {{ info.dataset?.slider_mode === 'text' ? tx('条') : unit }}</b>
      </div>
    </details>
    <p v-else-if="info.token_stats && 'unavailable' in info.token_stats" class="note">
      {{ info.token_stats.unavailable }}
    </p>
    <p v-else-if="info.scope === 'statistics'">{{ tx('连接底模的本地分词器后可查看实际 Token 长度。') }}</p>
    <template v-if="plan?.batch_counts?.length">
      <details
        v-if="!plan.data_stages?.length"
        class="batch-stats"
        :open="detail || !!plan.dropped || !!plan.peak_tokens"
      >
        <summary>
          {{
            tx(
              '每轮使用 {0} 个样本 · 实际微批 {1}{2} {3}',
              plan.examples,
              plan.batch_min,
              plan.batch_min !== plan.batch_max ? '–' + plan.batch_max : '',
              unit,
            )
          }}
        </summary>
        <p>
          {{ tx('每轮共 {0} 个微批', plan.batches) }}
          <span v-if="info.scope !== 'statistics' && plan.exposure != null">
            {{ tx('· 全程样本曝光 {0}{1} 次', plan.exposure_estimated ? tx('约 ') : '', plan.exposure) }}
          </span>
          <span v-if="plan.peak_tokens">{{ tx('· 单批图文最多 {0} Token', plan.peak_tokens) }}</span>
        </p>
        <div v-for="b in plan.batch_counts" class="bar-row" :key="b.size">
          <span>{{ tx('{0} {1} / 批', b.size, unit) }}</span>
          <div><i :style="{ width: (100 * b.batches) / plan.batches + '%' }"></i></div>
          <b>{{ tx('{0} 批', b.batches) }}</b>
        </div>
      </details>
      <p v-if="plan.dropped && !plan.data_stages?.length" class="note">
        {{ tx('已启用丢弃尾批，每轮跳过 {0} 个样本。数量较少的桶可能完全不参与训练。', plan.dropped) }}
      </p>
      <div v-if="info.scope === 'plan_preview'" class="duration inset-panel">
        <label>
          {{ tx('参考速度') }}
          <input :aria-label="tx('参考速度')" type="number" min="0" step="any" v-model.number="speed" />
          it/s
        </label>
        <strong>{{ tx('剩余 {0} 步约 {1}', remaining, estimate) }}</strong>
        <span>{{ tx('按每秒更新次数估算。默认以 1 it/s 试算，不含编码、保存、验证与采样开销。') }}</span>
      </div>
    </template>
  </section>
</template>
<style scoped>
.batch-report {
  font-size: 13px;
  line-height: 1.6;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
details {
  border-top: 1px solid var(--line);
  padding: 8px 0;
}
summary {
  cursor: pointer;
  color: var(--fg);
}
p {
  margin: 6px 0;
}
.note {
  color: var(--warn);
}
.bar-row {
  display: grid;
  grid-template-columns: minmax(78px, auto) 1fr minmax(55px, auto);
  align-items: center;
  gap: 10px;
  margin: 6px 0;
  font-size: 12px;
}
.bar-row div {
  height: 6px;
  background: var(--line);
}
.bar-row i {
  display: block;
  height: 100%;
  background: var(--a);
  min-width: 2px;
}
.bar-row b {
  text-align: right;
  font-weight: 500;
  color: var(--fg);
}
.res-list {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
  gap: 6px;
  margin-top: 8px;
}
.duration {
  display: flex;
  align-items: center;
  gap: 8px 22px;
  flex-wrap: wrap;
  background: var(--deep);
  padding: 12px;
}
.duration label {
  display: inline-flex;
  align-items: center;
  white-space: nowrap;
  gap: 8px;
}
.batch-report .duration label input {
  flex: 0 0 78px;
  width: 78px;
  min-width: 0;
}
.duration strong {
  color: var(--a);
}
.duration span {
  width: 100%;
  font-size: 12px;
}
</style>
