<script setup lang="ts">
import { computed } from 'vue'
import { Activity, MemoryStick, Timer } from '@lucide/vue'
import { points } from './state'
import { finished, type Run } from './protocol'
import { recentUpdates, scheduleChanges, timingStats } from './analysis'
import { diagnosis } from './diagnosis'
import Performance from './Performance.vue'
import StepDiagnosis from './StepDiagnosis.vue'
const props = defineProps<{ run: Run }>()
const recent = computed(() => recentUpdates(points.value, props.run.start_step ?? 0))
const timing = computed(() => timingStats(props.run))
const measured = computed(() => timing.value && diagnosis(timing.value))
const changes = computed(() => scheduleChanges(props.run))
const training = computed(() => props.run.performance?.find((e) => e.event === 'training'))
const unit = computed(() =>
  props.run.progress?.slider_mode === 'paired'
    ? '对'
    : props.run.progress?.slider_mode === 'text'
      ? '份'
      : '张',
)
const ms = (n: number) => (1000 * n).toFixed(n < 0.01 ? 2 : 1) + ' ms'
</script>
<template>
  <div class="analysis scroll" aria-label="训练性能分析">
    <div class="analysis-columns">
      <section v-if="recent" class="window">
        <h3>
          <Activity :size="16" />
          最近 {{ recent.rows.length }} 次更新
          <small>第 {{ recent.start }}–{{ recent.end }} 步</small>
        </h3>
        <dl>
          <div>
            <dt>更新速度</dt>
            <dd>
              {{ recent.speed.toFixed(2) }}
              <small>it/s</small>
            </dd>
          </div>
          <div v-if="recent.throughput != null">
            <dt>样本吞吐</dt>
            <dd>
              {{ recent.throughput.toFixed(2) }}
              <small>{{ unit }}/s</small>
            </dd>
          </div>
          <div>
            <dt>单步中位数</dt>
            <dd>{{ ms(recent.median) }}</dd>
          </div>
          <div title="90% 的更新耗时不超过此值">
            <dt>单步 P90</dt>
            <dd>{{ ms(recent.p90) }}</dd>
          </div>
        </dl>
        <div class="timings" role="img" :aria-label="'逐步耗时，最长 ' + ms(recent.peak)">
          <span v-for="r in recent.rows" :key="r.step" :title="'第 ' + r.step + ' 步 · ' + ms(r.seconds)">
            <i
              :style="{ height: (100 * r.seconds) / recent.peak + '%' }"
              :class="{ slow: r.seconds > recent.p90 }"
            ></i>
          </span>
        </div>
        <p>
          单步耗时，峰值 {{ ms(recent.peak) }}。最多取最近 128
          步，多步时跳过本次首步。排队、采样、验证和保存耗时另计。
        </p>
        <table v-if="recent.groups.length > 1">
          <thead>
            <tr>
              <th>每步样本</th>
              <th>步数</th>
              <th>平均耗时</th>
              <th>吞吐</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="g in recent.groups" :key="g.size">
              <td>{{ g.size }} {{ unit }}</td>
              <td>{{ g.count }}</td>
              <td>{{ ms(g.duration / g.count) }}</td>
              <td>{{ ((g.size * g.count) / g.duration).toFixed(2) }} {{ unit }}/s</td>
            </tr>
          </tbody>
        </table>
      </section>
      <section class="window" v-else>
        <h3>
          <Activity :size="16" />
          更新速度与吞吐
        </h3>
        <p>{{ finished(run.status) ? '该任务没有可用的逐步耗时。' : '等待首个完整的参数更新。' }}</p>
      </section>
      <StepDiagnosis v-if="measured && timing" :stats="timing" />
      <section v-else class="timing-hint">
        <h3>
          <Timer :size="16" />
          单步耗时分解
        </h3>
        <p v-if="timing?.profile_truncated">计时区间超过采集上限，已省略不完整的单步均值。</p>
        <p v-else-if="training?.kernel_profile && !finished(run.status)">
          已开启阶段计时，等待预热后的首个完整样本。
        </p>
        <p v-else>
          本次尚无分段计时数据。下次训练可在「训练加速」打开「训练阶段计时」，查看数据准备、前向、反向和优化器等耗时。最多采集
          32 步。
        </p>
      </section>
    </div>
    <section v-if="changes.length" class="scheduling">
      <h3>
        <MemoryStick :size="16" />
        自适应显存调度
        <small>最近 {{ changes.length }} 条</small>
      </h3>
      <div v-for="e in changes" :key="e.seq" class="adjustment">
        <span>{{ e.step == null ? '初始化' : '第 ' + e.step + ' 步' }}</span>
        <div>
          {{ e.message }}
          <span v-if="e.trigger === 'forecast' && e.projected_growth_bytes">
            · 预计需新增 {{ (e.projected_growth_bytes / 2 ** 20).toFixed(0) }} MiB
          </span>
        </div>
      </div>
    </section>
    <Performance v-if="run.result?.metrics" :stats="run.result.metrics" expanded />
    <p v-else-if="!finished(run.status)">训练结束后可查看全程耗时、显存峰值、缓存命中和算子执行情况。</p>
  </div>
</template>
<style scoped>
.analysis {
  font-size: 13px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  min-height: 0;
  padding: 3px 3px 12px 0;
}
.analysis-columns {
  display: grid;
  gap: 14px;
  grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
  margin-bottom: 12px;
}
h3 {
  font-size: 13px;
  color: var(--fg);
  margin: 0;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}
h3 svg {
  color: var(--a);
}
h3 small {
  font-weight: 400;
  margin-left: auto;
}
.window,
.timing-hint {
  padding: 14px;
  border-radius: var(--radius-menu);
  background: var(--panel);
}
dl {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(100px, 1fr));
  gap: 10px;
  margin: 14px 0;
}
dt,
p {
  font-size: 12px;
}
dd {
  margin: 4px 0 0;
  font-size: 16px;
  font-weight: 600;
  color: var(--fg);
  white-space: nowrap;
}
dl div:first-child dd {
  color: var(--a);
}
p {
  line-height: 1.65;
  margin: 7px 0 0;
}
.timings {
  display: flex;
  height: 55px;
  background: repeating-linear-gradient(to top, var(--border) 0 1px, transparent 1px 18px);
}
.timings span {
  display: flex;
  flex: 1;
  align-items: end;
  min-width: 0;
}
.timings i {
  width: 100%;
  background: var(--a);
  opacity: 0.7;
  min-height: 1px;
  border-right: 1px solid var(--surface);
}
.timings span:hover i {
  opacity: 1;
}
.timings .slow {
  background: var(--warn);
}
.scheduling {
  padding: 4px 0 12px;
}
.scheduling h3 {
  margin-bottom: 8px;
}
.adjustment {
  display: grid;
  grid-template-columns: 84px 1fr;
  padding: 6px 0;
  font-size: 12px;
  border-top: 1px solid var(--line);
  line-height: 1.5;
}
.adjustment > span {
  color: var(--a);
}
table {
  width: 100%;
  border-spacing: 0;
  font-size: 12px;
  margin-top: 8px;
}
td,
th {
  text-align: right;
  padding: 4px;
  border-top: 1px solid var(--line);
}
th:first-child,
td:first-child {
  text-align: left;
}
@container (max-width: 780px) {
  .analysis-columns {
    grid-template-columns: 1fr;
  }
}
</style>
