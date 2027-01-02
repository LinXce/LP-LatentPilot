<script setup lang="ts">
import { engineMessage } from '../i18n/engine.ts'
import { uiLocale, tx, messageMap } from '../i18n/core.ts'
import { computed } from 'vue'
import { AlertTriangle, ArrowRight, Check, Gauge, RotateCw, Square } from '@lucide/vue'
import { display, label } from '../flow/labels'
import { explainSaving } from '../flow/acceleration'
import { batchImpact, rerankBatch, strategyLabel, type Trial, type BatchGoal } from '../flow/tuning'
import ModeButtons from './ModeButtons.vue'
import TimingBreakdown from './TimingBreakdown.vue'
import type { Block } from '../flow/types'
import OperatorUsage from '../run/OperatorUsage.vue'
import Modal from './Modal.vue'
import { useTuning } from './useTuning'

const props = defineProps<{ node: Block }>()
const emit = defineEmits<{ close: [] }>()
const {
  context,
  planning,
  baseline,
  job,
  fast,
  fourBit,
  multiBucket,
  optimize,
  search,
  batch,
  goal,
  profile,
  effectiveBatch,
  invalidBatch,
  selected,
  trial,
  plan,
  error,
  running,
  stopping,
  saving,
  start,
  stop,
  apply,
} = useTuning(props.node, () => emit('close'))
const stages = messageMap({
  starting: '准备本机环境',
  checking: '核对本地模型与数据集',
  latents: '编码测速图片',
  text: '编码文本标签',
  testing: '测量训练更新',
  complete: '已完成',
  canceled: '已取消测速',
  failed: '未能完成测速',
})
const done = computed(() => job.value?.phase === 'complete')
const work = computed(() => job.value?.work)
const impact = computed(() => batchImpact(job.value, trial.value))
function changeGoal(next: BatchGoal) {
  if (!job.value || saving.value || goal.value === next) return
  const updated = rerankBatch(job.value, next)
  if (updated === job.value) return
  goal.value = next
  job.value = updated
  selected.value = updated.recommended ?? undefined
}
const searchChoices = [
  {
    key: 'operators',
    get label() {
      return tx('算子与显存')
    },
  },
  {
    key: 'batch',
    get label() {
      return tx('自动批次')
    },
  },
] as const
const goals = computed(
  () =>
    [
      { key: 'balanced', label: tx('均衡') },
      { key: 'throughput', label: tx('最大吞吐') },
      ...(context.value.cuda ? [{ key: 'memory' as const, label: tx('最低显存') }] : []),
    ] as const,
)
const rate = (r: Trial) => (work.value?.effective_batch ? r.images_per_sec : r.it_per_sec)
const labelOf = (r: Trial) => strategyLabel(r.id, work.value?.effective_batch, r.batch)
const first = computed(() => job.value?.results?.[0])
const unit = computed(() =>
  work.value?.slider_mode === 'paired'
    ? tx('对')
    : work.value?.slider_mode === 'text'
      ? tx('份噪声')
      : tx('张'),
)
const hardware = computed(() => {
  const machine = job.value?.machine
  if (!machine) return baseline.value?.machine?.name ?? (context.value.cuda ? 'CUDA' : 'CPU')
  return machine.device === 'cpu' && machine.threads ? tx('CPU · {0} 线程', machine.threads) : machine.name
})
const progress = computed(() => {
  const op = job.value
  if (op?.phase === 'checking' && op.read && op.total) return Math.min(1, op.read / op.total)
  if (op?.phase === 'testing' && op.count && op.steps)
    return (
      ((op.index ?? 0) + (op.step ?? 0) / op.steps) /
      (op.count + (!batch.value && optimize.value && !op.optimizing ? 3 : 0))
    )
  return undefined
})
const max = computed(() =>
  Math.max(0, ...(job.value?.results ?? []).map((r) => (r.inactive ? 0 : (rate(r) ?? 0)))),
)
const budget = computed(() => job.value?.selection_budget_mib ?? (job.value?.budget_gib ?? 0) * 1024)
const over = (r: Trial) => !!budget.value && (r.peak_reserved_mib ?? 0) > budget.value
const speed = (n: number) => n.toLocaleString(uiLocale(), { maximumFractionDigits: n < 0.1 ? 5 : 3 })
const memory = (mib?: number) =>
  mib == null ? '—' : mib < 1024 ? mib.toFixed(1) + ' MiB' : (mib / 1024).toFixed(2) + ' GiB'
const change = (r: Trial) => {
  const base = job.value?.results?.[0]?.it_per_sec
  if (!base || !r.it_per_sec || r.id === first.value?.id) return ''
  const gain = (r.it_per_sec / base - 1) * 100
  return (gain > 0 ? '+' : '') + gain.toFixed(1) + '%'
}
const plannedHost = (r: Trial) => (r.prefetch === false ? 0 : r.execution?.initial_prefetch_host_mib)
const comparison = computed(() => {
  const current = job.value?.results?.[0]
  const row = trial.value
  if (row && row.id === job.value?.recommended && job.value.saving) return explainSaving(job.value.saving)
  if (!row || row.id === current?.id || !current?.it_per_sec || !row.it_per_sec) return ''
  const gain = (row.it_per_sec / current.it_per_sec - 1) * 100
  const rate =
    Math.abs(gain) < 0.05
      ? tx('速度基本相同')
      : (gain > 0 ? tx('快 ') : tx('慢 ')) + Math.abs(gain).toFixed(1) + '%'
  const text = [tx('与{0}相比', labelOf(current)), rate]
  if (row.peak_reserved_mib != null && current.peak_reserved_mib != null) {
    const diff = row.peak_reserved_mib - current.peak_reserved_mib
    text.push(
      diff
        ? tx('峰值已保留显存{0}{1}', diff > 0 ? tx('多 ') : tx('少 '), memory(Math.abs(diff)))
        : tx('峰值已保留显存相同'),
    )
  }
  const before = plannedHost(current)
  const after = plannedHost(row)
  if (before != null && after != null && before !== after)
    text.push(
      tx(
        '权重预取预计{0}{1} 系统内存',
        after > before ? tx('多占 ') : tx('少占 '),
        memory(Math.abs(after - before)),
      ),
    )
  return text.join('，') + '。'
})
function back() {
  job.value = undefined
  selected.value = undefined
  error.value = ''
}
</script>
<template>
  <Modal
    :title="tx('本机测速')"
    class="speed-dialog"
    :class="{ cpu: !context.cuda }"
    :close-locked="saving"
    @close="emit('close')"
  >
    <div class="speed-target">
      <Gauge :size="18" />
      <strong>{{ context.target?.label || tx('训练任务') }}</strong>
      <span :title="job?.machine?.name">{{ hardware }}</span>
      <template v-if="context.cuda && job?.selection_budget_mib">
        <span v-if="context.budget && job.selection_budget_mib < context.budget * 1024">
          {{ tx('配置 {0} GiB', context.budget) }}
        </span>
        <span :title="tx('按当前显卡可用显存和配置预算取较小值')">
          {{ tx('本次上限 {0}', memory(job.selection_budget_mib)) }}
        </span>
      </template>
      <span v-else-if="context.cuda">
        {{ context.budget ? tx('预算 {0} GiB', context.budget) : tx('自动显存规划') }}
      </span>
    </div>
    <p class="error" v-if="context.reason">{{ context.reason }}</p>
    <template v-else-if="!running && !done">
      <ModeButtons
        v-if="context.canBatch"
        :title="tx('测速内容')"
        :active="search"
        :choices="searchChoices"
        @choose="search = $event"
      />
      <div v-if="batch" class="batch-controls">
        <label>
          {{ tx('有效批量') }}
          <input v-model.number="effectiveBatch" type="number" min="2" max="64" step="1" />
        </label>
        <ModeButtons :title="tx('优化目标')" :active="goal" :choices="goals" @choose="goal = $event" />
        <span v-if="invalidBatch" role="alert" class="speed-warning">
          {{ tx('请输入 2～64 之间的整数。') }}
        </span>
        <span v-else>
          {{ tx('微批 × 累积次数，最多累积 8 次。固定算子，比较完整批次的吞吐量。显存预算沿用训练加速。') }}
        </span>
      </div>
      <p v-else-if="baseline">
        {{ tx('以当前策略的规则方案为基准。匹配的本机测速可供智能自动和速度优先在预检时选用。') }}
      </p>
      <p>
        {{
          tx(
            '默认测试当前分支负载最重的分桶。每个分桶先预热 2 步，再计时 5 步。只测更新速度，不采样、不导出权重。',
          )
        }}
      </p>
      <p>
        {{
          tx(
            '测速期间会占用{0}。关闭窗口会取消测速，不会下载缺失的模型。',
            context.cuda ? tx('显卡和内存') : tx('CPU 和内存'),
          )
        }}
      </p>
      <label v-if="context.multiBucket" class="speed-option">
        <input type="checkbox" v-model="multiBucket" />
        {{ tx('多分辨率测速') }}
        <span>{{ tx('最多 3 个分桶，按{0}占比汇总', batch ? tx('样本') : tx('训练批次')) }}</span>
      </label>
      <label v-if="context.canProfile" class="speed-option">
        <input type="checkbox" v-model="profile" />
        {{ tx('分阶段计时') }}
        <span>{{ tx('查看数据、前向、反向和优化器耗时，额外计时会有少量开销') }}</span>
      </label>
      <label v-if="!batch && context.canOptimize" class="speed-option">
        <input type="checkbox" v-model="optimize" />
        {{ tx('自动调优') }}
        <span>{{ tx('根据首轮算子调用和显存最多加测 3 组') }}</span>
      </label>
      <label v-if="!batch && context.fast" class="speed-option">
        <input type="checkbox" v-model="fast" />
        {{ tx('同时测试 BF16 加速') }}
      </label>
      <label v-if="!batch && context.fourBit" class="speed-option">
        <input type="checkbox" v-model="fourBit" />
        {{ tx('同时测试实验性 NVFP4 反向') }}
      </label>
      <p v-if="!batch && (context.fast || context.fourBit)" class="speed-warning">
        {{ tx('附加模式可能改变训练数值。测速不会改变工作流，应用前可以查看差异。') }}
      </p>
      <p v-if="job?.phase === 'canceled'" role="status">{{ tx('已取消测速，原设置保持不变。') }}</p>
    </template>
    <p class="workload" v-if="(running || done) && work">
      <template v-if="work.effective_batch">
        {{
          tx(
            '有效批量 {0} · {1} · 覆盖 {2} / {3} {4}',
            work.effective_batch,
            goals.find((g) => g.key === work?.goal)?.label,
            work.covered_batches,
            work.total_batches,
            unit,
          )
        }}
      </template>
      <template v-else-if="work.multi_bucket && work.segments">
        {{
          tx(
            '{0} 个分桶 · 覆盖每轮 {1} / {2} 批',
            work.segments.length,
            work.covered_batches,
            work.total_batches,
          )
        }}
      </template>
      <template v-else>{{ tx('{0} 像素 · 微批 {1}', work.bucket.join(' × '), work.batch) }}</template>
      <template v-if="!work.effective_batch">{{ tx('· 累积 {0} 次', work.accumulation) }}</template>
      <span v-if="work.accumulation !== work.requested_accumulation">
        {{ tx('（原设 {0} 次，按可用批次取样，测速最多累积 8 次）', work.requested_accumulation) }}
      </span>
      {{ tx('· 每组预热 {0} 步 · 计时 {1} 步', work.warmup, work.measured) }}
      <span v-if="work.segments?.some((s) => s.preservation)">{{ tx('· 含保持底模的额外前向') }}</span>
      <span v-if="work.stage_scope === 'all'">
        {{ tx('· 按全部可训练权重测速，各阶段实际负载可能更小') }}
      </span>
      <template v-if="done && job?.optimized">
        · {{ job.extra_candidates ? tx('追加实测 {0} 组', job.extra_candidates) : tx('无需加测') }}
      </template>
    </p>
    <div v-if="running" class="speed-progress" role="status">
      <span v-if="stopping">{{ tx('正在取消并释放资源…') }}</span>
      <template v-else>
        <span>
          {{ job?.optimizing ? tx('自动调优 · 追加实测') : job ? stages[job.phase] : stages.starting }}
        </span>
        <span v-if="job?.candidate">
          {{
            tx(
              '{0} / {1}　{2}　{3} / {4} 步',
              (job.index ?? 0) + 1,
              job.count,
              strategyLabel(job.candidate, work?.effective_batch),
              job.step,
              job.steps,
            )
          }}
        </span>
      </template>
      <div class="meter" :class="{ pending: progress === undefined }">
        <i :style="progress !== undefined ? { transform: 'scaleX(' + progress + ')' } : undefined" />
      </div>
      <p>{{ tx('可以随时取消。取消后丢弃本次结果，工作流保持不变。') }}</p>
    </div>
    <template v-if="(done || running) && job?.results?.length">
      <div v-if="done && job.batch_choices" class="batch-controls">
        <ModeButtons
          :title="tx('优化目标')"
          compact
          :active="goal"
          :choices="goals"
          :disabled="saving"
          @choose="changeGoal"
        />
        <span>{{ tx('沿用本次结果，切换目标无需重新测速。') }}</span>
      </div>
      <div class="speed-heading">
        <strong>
          {{
            work?.effective_batch
              ? tx('微批 × 累积')
              : work?.multi_bucket
                ? tx('加权更新速度')
                : tx('更新速度')
          }}
        </strong>
        <span>{{ tx('{0}/秒', work?.effective_batch ? unit : tx('步')) }}</span>
        <span v-if="context.cuda" :title="tx('含实际使用的张量和分配器预留的复用空间')">
          {{ tx('峰值已保留') }}
        </span>
      </div>
      <div role="group" :aria-label="tx('测速方案')" class="speed-results">
        <button
          v-for="r in job.results"
          :key="r.id"
          type="button"
          :aria-pressed="selected === r.id"
          :disabled="!done || saving || !!r.error || !!r.inactive"
          @click="selected = r.id"
          class="speed-row"
        >
          <span class="which">
            <span>{{ labelOf(r) }}</span>
            <small v-if="r.id === job.recommended">
              <Check :size="13" />
              {{ tx('推荐') }}
            </small>
          </span>
          <template v-if="r.it_per_sec && !r.inactive">
            <span class="track"><i :style="{ width: (100 * (rate(r) ?? 0)) / max + '%' }" /></span>
            <span class="speed-number">
              {{ speed(rate(r) ?? 0) }}
              <small>{{ change(r) }}</small>
            </span>
            <span v-if="context.cuda" :class="{ over: over(r) }">
              {{ memory(r.peak_reserved_mib) }}
              <small v-if="over(r)">{{ tx('超出预算') }}</small>
            </span>
          </template>
          <span v-else class="trial-error" :class="{ inactive: r.inactive }">
            {{ engineMessage(r.error || r.inactive || '') }}
          </span>
        </button>
      </div>
      <template v-if="done">
        <div class="speed-summary" v-if="trial">
          <div class="sample-rate">
            <strong>{{ labelOf(trial) }}</strong>
            <span v-if="work?.effective_batch && trial.it_per_sec && trial.dataset_stage_count">
              {{
                tx(
                  '{0} 步/秒 · {1} 个数据集阶段 · 共 {2} 轮 / {3} 步',
                  speed(trial.it_per_sec),
                  trial.dataset_stage_count,
                  trial.total_epochs,
                  trial.total_steps,
                )
              }}
            </span>
            <span v-else-if="work?.effective_batch && trial.it_per_sec">
              {{
                tx(
                  '{0} 步/秒 · 每轮 {1} 步 · 共 {2} 步',
                  speed(trial.it_per_sec),
                  trial.steps_per_epoch,
                  trial.total_steps,
                )
              }}
            </span>
            <span v-else-if="trial.images_per_sec">
              {{ tx('{0} {1}/秒', speed(trial.images_per_sec), unit) }}
            </span>
            <span v-if="trial.median_it_per_sec">
              {{ tx('单步中位速度 {0} 步/秒', speed(trial.median_it_per_sec)) }}
            </span>
            <span v-if="context.cuda">{{ tx('峰值已分配 {0}', memory(trial.peak_allocated_mib)) }}</span>
          </div>
          <div
            v-if="context.cuda && (trial.activation_mib || trial.muon_compact_calls || trial.gates)"
            class="sample-rate"
          >
            <span v-if="trial.activation_mib">
              {{ tx('计划缓存激活 {0}', memory(trial.activation_mib)) }}
            </span>
            <span v-if="trial.gates">{{ tx('门控缓存 {0} 层', trial.gates) }}</span>
            <span v-if="trial.muon_compact_calls">
              {{ tx('Muon 小批量算子 {0} 次', trial.muon_compact_calls) }}
            </span>
          </div>
          <template v-if="work?.multi_bucket && trial.segments?.length">
            <table class="bucket-rates" :aria-label="tx('各分桶实测')">
              <thead>
                <tr>
                  <th>{{ tx('分辨率 · 微批') }}</th>
                  <th>{{ work?.effective_batch ? tx('每轮样本') : tx('每轮批次') }}</th>
                  <th>{{ tx('步/秒') }}</th>
                  <th>{{ tx('{0}/秒', unit) }}</th>
                  <th>{{ tx('单步范围 (ms)') }}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(s, i) in trial.segments" :key="i">
                  <th scope="row">
                    {{ s.bucket.join(' × ') }} · {{ s.batch }}
                    <small v-if="s.text_tokens">{{ tx('文本 {0} Token', s.text_tokens) }}</small>
                  </th>
                  <td>{{ s.batches }}</td>
                  <td>{{ speed(s.it_per_sec) }}</td>
                  <td>{{ speed(s.images_per_sec) }}</td>
                  <td>{{ speed(s.min_ms) }} – {{ speed(s.max_ms) }}</td>
                </tr>
              </tbody>
            </table>
            <p>
              {{
                tx(
                  '按选中分桶的{0}占比加权单步耗时。尾批与混合累积的实际速度可能不同。',
                  work?.effective_batch ? tx('样本') : tx('批次'),
                )
              }}
            </p>
          </template>
          <p v-if="comparison" class="speed-comparison">{{ comparison }}</p>
          <div class="sample-rate" v-if="context.cuda && trial.attention && !trial.execution">
            <span v-if="Object.keys(trial.attention).length">
              {{ tx('观测到的注意力后端 {0}', Object.keys(trial.attention).join(' / ')) }}
            </span>
            <span v-if="trial.nvfp4_calls">{{ tx('NVFP4 调用 {0} 次', trial.nvfp4_calls) }}</span>
            <span v-if="trial.prefetch">{{ tx('已使用权重预取') }}</span>
          </div>
          <OperatorUsage v-if="trial.execution" :stats="trial.execution" />
          <TimingBreakdown
            v-if="trial.timeline"
            :value="trial.timeline"
            :compare="first?.id === trial.id ? undefined : first?.timeline"
          />
          <div class="speed-diff" v-for="(value, k) in trial.training" :key="k">
            <span>{{ label('training.' + k) }}</span>
            <s>{{ display(job.original_training?.[k]) }}</s>
            <ArrowRight :size="13" aria-hidden="true" />
            <strong>{{ display(value) }}</strong>
          </div>
          <p v-if="impact" class="speed-warning" role="status">
            {{ tx('应用后将改变训练计划。{0}。', impact) }}
          </p>
          <p v-if="trial.partial" class="speed-warning">
            {{ tx('分桶或轮末有不足一批的样本，实际有效批量可能低于目标。') }}
          </p>
          <div class="speed-diff" v-for="(value, k) in trial.changes" :key="k">
            <span>{{ label('runtime.' + k) }}</span>
            <s>{{ display(job.original?.[k]) }}</s>
            <ArrowRight :size="13" aria-hidden="true" />
            <strong>{{ display(value) }}</strong>
          </div>
          <p v-if="trial.id === 'current'">{{ tx('维持当前运行设置。') }}</p>
          <p v-if="plan?.change?.isolated">
            {{ tx('应用时会为当前分支复制共享节点，其他任务保持原设置。') }}
          </p>
          <p v-if="plan?.change && job?.acceleration">
            {{ tx('应用后将当前分支切换为「自定义」，固定测速方案。') }}
          </p>
          <p v-if="over(trial)" class="speed-warning">
            {{ tx('峰值已保留显存超出规划预算，正式训练可能显存不足。') }}
          </p>
        </div>
        <p v-if="!job.recommended" class="speed-warning">
          {{ tx('没有在预算内完成的方案，暂不推荐调整。') }}
        </p>
        <p v-for="item in work?.skipped" :key="item.batch" class="speed-notes">
          {{ tx('已跳过 {0} × {1}　{2}', item.batch, item.accumulation, engineMessage(item.reason)) }}
        </p>
        <p class="speed-notes">
          {{ job.cached ? tx('复用本机记录') : tx('本机实测')
          }}{{ job.measured_at ? ' · ' + new Date(job.measured_at * 1000).toLocaleString() : '' }}。
          <template v-if="job.batch_choices">
            {{ tx('最大吞吐按平均和中位速度中的较小值排序。') }}
            <template v-if="context.cuda">
              {{ tx('均衡模式要求两项速度损失均不超过 2%，并且至少节省 128 MiB 已保留显存。') }}
            </template>
            {{ tx('微批划分会影响样本顺序和训练结果。') }}
          </template>
          <template v-else-if="work?.effective_batch">
            {{ tx('比较平均和中位吞吐中的较小值。更改批量会影响每轮步数和训练结果。') }}
          </template>
          <template v-else-if="job.selection_strategy === 'auto' || job.selection_strategy === 'memory'">
            {{
              tx(
                '首先比较平均和中位速度。两项损失都不超过 {0} 时， 优先采用至少节省 128 MiB 的组合。',
                job.selection_strategy === 'auto' ? '2%' : '10%',
              )
            }}
          </template>
          <template v-else>
            {{ tx('当前设置在预算内时，平均速度和单步中位速度都提高至少 3% 才推荐更换。') }}
          </template>
          {{ tx('短测不含加载、编码、验证、采样和保存时间。') }}
        </p>
      </template>
    </template>
    <p v-if="error || job?.error || plan?.error" role="alert" class="error">
      <AlertTriangle :size="14" />
      {{ engineMessage(error || job?.error || plan?.error || '') }}
    </p>
    <template #footer>
      <button v-if="running" type="button" class="outline" :disabled="stopping" @click="stop">
        <Square :size="14" />
        {{ tx('取消测速') }}
      </button>
      <template v-else-if="done">
        <button type="button" :disabled="saving" @click="back">{{ tx('测速设置') }}</button>
        <button type="button" :disabled="saving" @click="start(true)">
          <RotateCw :size="14" />
          {{ tx('重新测速') }}
        </button>
        <div class="grow" />
        <button type="button" class="primary" :disabled="saving || !plan?.change" @click="apply">
          <Check :size="15" />
          {{ saving ? tx('核对中…') : tx('应用到草稿') }}
        </button>
      </template>
      <template v-else>
        <button type="button" class="outline" @click="emit('close')">{{ tx('返回') }}</button>
        <button
          type="button"
          class="primary"
          :disabled="planning || !!context.reason || invalidBatch"
          @click="start()"
        >
          <Gauge :size="15" />
          {{ tx('开始测速') }}
        </button>
      </template>
    </template>
  </Modal>
</template>
<style scoped src="./tuning.css"></style>
