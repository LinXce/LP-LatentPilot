<script setup lang="ts">
import { computed, ref } from 'vue'
import DataUsage from './DataUsage.vue'
import type { Check } from '../flow/checkReport'
const props = defineProps<{ info: Check }>()
const plan = computed(() => props.info.plan)
const unit = computed(() =>
  props.info.dataset?.slider_mode === 'paired'
    ? '对'
    : props.info.dataset?.slider_mode === 'text'
      ? '份噪声'
      : '张',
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
    return '请输入正数'
  const sec = Math.ceil(remaining.value / speed.value)
  const h = Math.floor(sec / 3600),
    m = Math.floor((sec % 3600) / 60)
  return (
    (h ? h + ' 小时 ' : '') + (m ? m + ' 分 ' : '') + (sec % 60 || (!m && !h) ? (sec % 60) + ' 秒' : '')
  )
})
</script>
<template>
  <section class="batch-report">
    <p class="note" v-if="info.plan_pending">{{ info.plan_pending }}</p>
    <details v-if="info.dataset?.resolutions?.length">
      <summary>原始分辨率 · {{ info.dataset.resolution_count }} 种</summary>
      <div class="res-list">
        <span v-for="s in info.dataset.resolutions" :key="s.width + '-' + s.height">
          {{ s.width }} × {{ s.height }}　{{ s.files }} 张
        </span>
      </div>
      <p v-if="(info.dataset.resolution_count ?? 0) > 50">按文件数显示前 50 种分辨率。</p>
    </details>
    <DataUsage
      v-if="plan?.by_source && info.dataset?.slider_mode !== 'text'"
      :paired="info.dataset?.slider_mode === 'paired'"
      :key="info.id"
      :plan="plan"
      :resumed="!!info.start_step"
      :per-epoch="info.scope === 'statistics'"
      :detail="detail"
    />
    <details v-if="stats" :open="detail" class="token-stats">
      <summary>
        {{ info.dataset?.slider_mode === 'text' ? '提示词' : '文本标签' }} Token ·
        <template v-if="stats.source_maximum != null">T5</template>
        中位数 {{ stats.median }}　P95 {{ stats.p95 }}　最长 {{ stats.maximum }}
        <template v-if="stats.source_maximum != null">· Qwen3 最长 {{ stats.source_maximum }}</template>
      </summary>
      <p>
        <template v-if="stats.source_maximum != null">T5 含结束符</template>
        <template v-else-if="stats.template_suffix">
          含 {{ stats.template_suffix }} 个模板后缀 Token，已排除系统前缀
        </template>
        <template v-else>含聊天模板</template>
        · 最短 {{ stats.minimum }} · 平均 {{ stats.average }} · 上限
        {{ stats.limit || '不限制' }}
        <template v-if="stats.empty">· 空提示 {{ stats.empty }}</template>
      </p>
      <p v-if="stats.context_floor">
        两套分词结果分别检查上限。下图统计 T5 的实际长度，每个样本的批次预算至少计入
        {{ stats.context_floor }} 个文本 Token。
      </p>
      <div class="bar-row" v-for="b in stats.bins" :key="b.to">
        <span>{{ b.from }}–{{ b.to }}</span>
        <div><i :style="{ width: (100 * b.files) / stats.count + '%' }"></i></div>
        <b>{{ b.files }} {{ info.dataset?.slider_mode === 'text' ? '条' : unit }}</b>
      </div>
    </details>
    <p v-else-if="info.token_stats && 'unavailable' in info.token_stats" class="note">
      {{ info.token_stats.unavailable }}
    </p>
    <p v-else-if="info.scope === 'statistics'">连接底模的本地分词器后可查看实际 Token 长度。</p>
    <template v-if="plan?.batch_counts?.length">
      <details class="batch-stats" :open="detail || !!plan.dropped || !!plan.peak_tokens">
        <summary>
          每轮使用 {{ plan.examples }} 个样本 · 实际微批 {{ plan.batch_min
          }}{{ plan.batch_min !== plan.batch_max ? '–' + plan.batch_max : '' }} {{ unit }}
        </summary>
        <p>
          每轮共 {{ plan.batches }} 个微批
          <span v-if="info.scope !== 'statistics' && plan.exposure != null">
            · 全程样本曝光 {{ plan.exposure_estimated ? '约 ' : '' }}{{ plan.exposure }} 次
          </span>
          <span v-if="plan.peak_tokens">· 单批图文最多 {{ plan.peak_tokens }} Token</span>
        </p>
        <div v-for="b in plan.batch_counts" class="bar-row" :key="b.size">
          <span>{{ b.size }} {{ unit }} / 批</span>
          <div><i :style="{ width: (100 * b.batches) / plan.batches + '%' }"></i></div>
          <b>{{ b.batches }} 批</b>
        </div>
      </details>
      <p v-if="plan.dropped" class="note">
        已启用丢弃尾批，每轮跳过 {{ plan.dropped }} 个样本。数量较少的桶可能完全不参与训练。
      </p>
      <div v-if="info.scope === 'plan_preview'" class="duration inset-panel">
        <label>
          参考速度
          <input aria-label="参考速度" type="number" min="0" step="any" v-model.number="speed" />
          it/s
        </label>
        <strong>剩余 {{ remaining }} 步约 {{ estimate }}</strong>
        <span>按每秒更新次数估算。默认以 1 it/s 试算，不含编码、保存、验证与采样开销。</span>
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
