<script setup lang="ts">
import { computed } from 'vue'
import { AlertTriangle, ArrowRight, Check, Gauge, RotateCw, Square } from '@lucide/vue'
import { display, label } from '../flow/labels'
import { strategies, type Trial } from '../flow/tuning'
import type { Block } from '../flow/types'
import Modal from './Modal.vue'
import { useTuning } from './useTuning'

const props = defineProps<{ node: Block }>()
const emit = defineEmits<{ close: [] }>()
const {
  context,
  job,
  fast,
  fourBit,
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
const stages = {
  starting: '准备本机环境',
  checking: '核对本地模型与数据集',
  latents: '编码测速图片',
  text: '编码文本标签',
  testing: '测量训练更新',
  complete: '已完成',
  canceled: '已取消测速',
  failed: '未能完成测速',
}
const done = computed(() => job.value?.phase === 'complete')
const work = computed(() => job.value?.work)
const hardware = computed(() => {
  const machine = job.value?.machine
  if (!machine) return context.value.cuda ? 'CUDA' : 'CPU'
  return machine.device === 'cpu' && machine.threads ? 'CPU · ' + machine.threads + ' 线程' : machine.name
})
const progress = computed(() => {
  const op = job.value
  if (op?.phase === 'checking' && op.read && op.total) return Math.min(1, op.read / op.total)
  if (op?.phase === 'testing' && op.count && op.steps)
    return ((op.index ?? 0) + (op.step ?? 0) / op.steps) / op.count
  return undefined
})
const max = computed(() =>
  Math.max(0, ...(job.value?.results ?? []).map((r) => (r.inactive ? 0 : (r.it_per_sec ?? 0)))),
)
const over = (r: Trial) =>
  !!job.value?.budget_gib && (r.peak_reserved_mib ?? 0) > job.value.budget_gib * 1024
const speed = (n: number) => n.toLocaleString('zh-CN', { maximumFractionDigits: n < 0.1 ? 5 : 3 })
const memory = (mib?: number) =>
  mib == null ? '—' : mib < 1024 ? mib.toFixed(1) + ' MiB' : (mib / 1024).toFixed(2) + ' GiB'
const change = (r: Trial) => {
  const base = job.value?.results?.[0]?.it_per_sec
  if (!base || !r.it_per_sec || r.id === 'current') return ''
  const gain = (r.it_per_sec / base - 1) * 100
  return (gain > 0 ? '+' : '') + gain.toFixed(1) + '%'
}
const comparison = computed(() => {
  const current = job.value?.results?.[0]
  const row = trial.value
  if (!row || row.id === 'current' || !current?.it_per_sec || !row.it_per_sec) return ''
  const gain = (row.it_per_sec / current.it_per_sec - 1) * 100
  const rate =
    Math.abs(gain) < 0.05 ? '速度基本相同' : (gain > 0 ? '快 ' : '慢 ') + Math.abs(gain).toFixed(1) + '%'
  const text = ['与当前设置相比', rate]
  if (row.peak_reserved_mib != null && current.peak_reserved_mib != null) {
    const diff = row.peak_reserved_mib - current.peak_reserved_mib
    text.push(
      diff ? '峰值已保留显存' + (diff > 0 ? '多 ' : '少 ') + memory(Math.abs(diff)) : '峰值已保留显存相同',
    )
  }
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
    title="本机测速"
    class="speed-dialog"
    :class="{ cpu: !context.cuda }"
    :close-locked="saving"
    @close="emit('close')"
  >
    <div class="speed-target">
      <Gauge :size="18" />
      <strong>{{ context.target?.label || '训练任务' }}</strong>
      <span :title="job?.machine?.name">{{ hardware }}</span>
      <span v-if="context.cuda">
        {{ context.budget ? '预算 ' + context.budget + ' GiB' : '自动显存规划' }}
      </span>
    </div>
    <p class="error" v-if="context.reason">{{ context.reason }}</p>
    <template v-else-if="!running && !done">
      <p>
        使用当前分支的一批本地训练素材，对比运行设置。每个方案先预热 2 步，再计时 5
        步。只测更新速度，不采样、不导出权重。
      </p>
      <p>
        测速期间会占用{{
          context.cuda ? '显卡和内存' : 'CPU 和内存'
        }}。关闭窗口会取消测速，不会下载缺失的模型。
      </p>
      <label v-if="context.fast" class="speed-option">
        <input type="checkbox" v-model="fast" />
        同时测试 BF16 加速
      </label>
      <label v-if="context.fourBit" class="speed-option">
        <input type="checkbox" v-model="fourBit" />
        同时测试实验性 NVFP4 反向
      </label>
      <p v-if="context.fast || context.fourBit" class="speed-warning">
        附加模式可能改变训练数值。测速不会改变工作流，应用前可以查看差异。
      </p>
      <p v-if="job?.phase === 'canceled'" role="status">已取消测速，原设置保持不变。</p>
    </template>
    <p class="workload" v-if="(running || done) && work">
      {{ work.bucket.join(' × ') }} 像素 · 微批 {{ work.batch }} · 累积 {{ work.accumulation }} 次
      <span v-if="work.accumulation !== work.requested_accumulation">
        （原设 {{ work.requested_accumulation }} 次，按可用批次取样，测速最多累积 8 次）
      </span>
      · 预热 {{ work.warmup }} 步 · 计时 {{ work.measured }} 步
    </p>
    <div v-if="running" class="speed-progress" role="status">
      <span v-if="stopping">正在取消并释放资源…</span>
      <template v-else>
        <span>{{ job ? stages[job.phase] : stages.starting }}</span>
        <span v-if="job?.candidate">
          {{ (job.index ?? 0) + 1 }} / {{ job.count }}　{{ strategies[job.candidate] }}　{{ job.step }} /
          {{ job.steps }} 步
        </span>
      </template>
      <div class="meter" :class="{ pending: progress === undefined }">
        <i :style="progress !== undefined ? { transform: 'scaleX(' + progress + ')' } : undefined" />
      </div>
      <p>可以随时取消。取消后丢弃本次结果，工作流保持不变。</p>
    </div>
    <template v-if="(done || running) && job?.results?.length">
      <div class="speed-heading">
        <strong>更新速度</strong>
        <span>步/秒</span>
        <span v-if="context.cuda" title="含实际使用的张量和分配器预留的复用空间">峰值已保留</span>
      </div>
      <div role="group" aria-label="测速方案" class="speed-results">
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
            <span>{{ strategies[r.id] }}</span>
            <small v-if="r.id === job.recommended">
              <Check :size="13" />
              推荐
            </small>
          </span>
          <template v-if="r.it_per_sec && !r.inactive">
            <span class="track"><i :style="{ width: (100 * r.it_per_sec) / max + '%' }" /></span>
            <span class="speed-number">
              {{ speed(r.it_per_sec) }}
              <small>{{ change(r) }}</small>
            </span>
            <span v-if="context.cuda" :class="{ over: over(r) }">
              {{ memory(r.peak_reserved_mib) }}
              <small v-if="over(r)">超出预算</small>
            </span>
          </template>
          <span v-else class="trial-error" :class="{ inactive: r.inactive }">
            {{ r.error || r.inactive }}
          </span>
        </button>
      </div>
      <template v-if="done">
        <div class="speed-summary" v-if="trial">
          <div class="sample-rate">
            <strong>{{ strategies[trial.id] }}</strong>
            <span v-if="trial.images_per_sec">{{ speed(trial.images_per_sec) }} 张/秒</span>
            <span v-if="trial.median_it_per_sec">
              单步中位速度 {{ speed(trial.median_it_per_sec) }} 步/秒
            </span>
            <span v-if="context.cuda">峰值已分配 {{ memory(trial.peak_allocated_mib) }}</span>
          </div>
          <p v-if="comparison" class="speed-comparison">{{ comparison }}</p>
          <div class="sample-rate" v-if="context.cuda && trial.attention">
            <span v-if="Object.keys(trial.attention).length">
              观测到的注意力后端 {{ Object.keys(trial.attention).join(' / ') }}
            </span>
            <span v-if="trial.nvfp4_calls">NVFP4 调用 {{ trial.nvfp4_calls }} 次</span>
            <span v-if="trial.prefetch">已使用权重预取</span>
          </div>
          <div class="speed-diff" v-for="(value, k) in trial.changes" :key="k">
            <span>{{ label('runtime.' + k) }}</span>
            <s>{{ display(job.original?.[k]) }}</s>
            <ArrowRight :size="13" aria-hidden="true" />
            <strong>{{ display(value) }}</strong>
          </div>
          <p v-if="trial.id === 'current'">维持当前运行设置。</p>
          <p v-if="plan?.change?.isolated">应用时会为当前分支复制共享节点，其他任务保持原设置。</p>
          <p v-if="over(trial)" class="speed-warning">峰值已保留显存超出规划预算，正式训练可能显存不足。</p>
        </div>
        <p v-if="!job.recommended" class="speed-warning">没有在预算内完成的方案，暂不推荐调整。</p>
        <p class="speed-notes">
          {{ job.cached ? '复用本机记录' : '本机实测'
          }}{{ job.measured_at ? ' · ' + new Date(job.measured_at * 1000).toLocaleString() : '' }}。
          当前设置在预算内时，平均速度和单步中位速度都提高至少 3%
          才推荐更换。短测不含加载、编码、验证、采样和保存时间。
        </p>
      </template>
    </template>
    <p v-if="error || job?.error || plan?.error" role="alert" class="error">
      <AlertTriangle :size="14" />
      {{ error || job?.error || plan?.error }}
    </p>
    <template #footer>
      <button v-if="running" type="button" class="outline" :disabled="stopping" @click="stop">
        <Square :size="14" />
        取消测速
      </button>
      <template v-else-if="done">
        <button type="button" :disabled="saving" @click="back">测速设置</button>
        <button type="button" :disabled="saving" @click="start(true)">
          <RotateCw :size="14" />
          重新测速
        </button>
        <div class="grow" />
        <button type="button" class="primary" :disabled="saving || !plan?.change" @click="apply">
          <Check :size="15" />
          {{ saving ? '核对中…' : '应用到草稿' }}
        </button>
      </template>
      <template v-else>
        <button type="button" class="outline" @click="emit('close')">返回</button>
        <button type="button" class="primary" :disabled="!!context.reason" @click="start()">
          <Gauge :size="15" />
          开始测速
        </button>
      </template>
    </template>
  </Modal>
</template>
<style scoped src="./tuning.css"></style>
