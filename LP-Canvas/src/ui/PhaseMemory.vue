<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { highestMemory, stageMemory } from '../run/memory'
import { bytes } from '../format'

const props = defineProps<{
  stats?: Record<string, number>
  expected?: Record<string, number>
  source?: 'history' | 'similar'
}>()
const rows = computed(() => stageMemory(props.stats, props.expected))
const peak = computed(() => highestMemory(rows.value))
const size = (n: number) => bytes(n * 1048576)
</script>
<template>
  <section class="phase-memory" v-if="peak" :aria-label="tx('分阶段显存')">
    <strong v-if="expected">
      {{ tx('{0} · 分阶段预留峰值参考', source === 'history' ? tx('同配置') : tx('相近任务')) }}
    </strong>
    <strong v-else>{{ tx('分阶段显存峰值 · 已分配 / 已保留') }}</strong>
    <div class="peak-label">
      {{ tx('已记录阶段中保留最高 · {0} {1}', peak.labels.join(tx('、')), size(peak.reserved)) }}
    </div>
    <dl>
      <div v-for="row in rows" :key="row.key" :class="{ highest: row.reserved === peak.reserved }">
        <dt>{{ row.label }}</dt>
        <dd>
          <template v-if="row.allocated">{{ size(row.allocated) }} /</template>
          {{ size(row.reserved) }}
        </dd>
      </div>
    </dl>
    <small v-if="expected">
      {{ tx('仅列有匹配记录的阶段。不同显卡、分桶和缓存状态会改变实际峰值。') }}
    </small>
    <small v-else>
      {{
        tx('已保留包含已分配。各阶段在不同时间或进程中运行，峰值不能相加。缓存完全命中时省略相应编码阶段。')
      }}
    </small>
  </section>
</template>
<style scoped>
.phase-memory {
  margin-top: 12px;
  font-size: 12px;
  line-height: 1.5;
  font-variant-numeric: tabular-nums;
  color: var(--fg);
}
dl {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 155px), 1fr));
  gap: 6px;
  margin: 6px 0;
}
dl div {
  padding: 6px 9px;
  background: var(--tint-bg);
  border-left: 2px solid var(--accent-line);
}
.peak-label {
  margin-top: 4px;
  font-weight: 600;
  color: var(--a);
}
dl .highest {
  border-left-color: var(--a);
}
.highest dt,
.highest dd {
  color: var(--a);
}
dt,
small {
  font-size: 12px;
  color: var(--muted);
}
dd {
  margin: 0;
  font-weight: 600;
  overflow-wrap: anywhere;
}
</style>
