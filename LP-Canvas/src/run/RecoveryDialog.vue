<script setup lang="ts">
import { errorMessage } from '../format'
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { ArrowRight, ShieldCheck, TriangleAlert } from '@lucide/vue'
import Modal from '../ui/Modal.vue'
import { api, online } from '../client'
import { data, error as fileError, loading, loadAssets } from './assets'
import { creating, derive } from './history'
import { folderProblem, resultFiles } from './resultInfo'
import { tab } from './state'
import { currentStep, stages, type Run } from './protocol'
import ParamSelect from '../ui/ParamSelect.vue'
import type { Advice, RecoveryMode } from './recovery'
const props = defineProps<{ run: Run }>()
const emit = defineEmits<{ close: [] }>()
const info = shallowRef<Advice>()
const option = ref(0)
const actions = computed(() =>
  info.value?.change ? [info.value.change, ...(info.value.alternatives ?? [])] : [],
)
const change = computed(() => actions.value[option.value])
const progress = computed(() => currentStep(props.run))
const error = ref(''),
  mode = ref<RecoveryMode>('copy'),
  apply = ref(false)
const files = computed(() => {
  const result = resultFiles(data.value, props.run.plan.total_steps)
  const checked = info.value?.resume_check
  if (checked)
    result.resume = data.value?.checkpoints.find(
      (c) => c.id === checked.id && c.step === checked.step && !c.inspect_only,
    )
  return result
})
const chosen = computed(() =>
  mode.value === 'state' ? files.value.resume : mode.value === 'weights' ? files.value.weight : undefined,
)
const locked = computed(
  () =>
    creating.value ||
    !online.value ||
    loading.value ||
    !info.value ||
    (mode.value !== 'copy' && !chosen.value),
)
const conflict = computed(
  () =>
    change.value?.restart && (mode.value === 'state' || (mode.value === 'copy' && info.value?.from_state)),
)
const ctrl = new AbortController()
watch(mode, () => {
  apply.value = false
  error.value = ''
})
watch(option, () => {
  apply.value = false
  error.value = ''
})
onMounted(async () => {
  try {
    const [advice] = await Promise.all([
      api<Advice>('/runs/' + props.run.id + '/recovery', undefined, true, ctrl.signal),
      props.run.directory ? loadAssets() : undefined,
    ])
    if (ctrl.signal.aborted) return
    info.value = advice
    if (files.value.resume && props.run.status !== 'succeeded') mode.value = 'state'
    else if (files.value.weight && props.run.status !== 'succeeded') mode.value = 'weights'
  } catch (e) {
    if (!ctrl.signal.aborted) error.value = String(e)
  }
})
onBeforeUnmount(() => ctrl.abort())
async function draft(inspect: boolean) {
  if (locked.value) return
  error.value = ''
  try {
    await derive(props.run.id, mode.value, chosen.value?.id, undefined, {
      inspect,
      change: apply.value && !conflict.value ? change.value : undefined,
    })
  } catch (e) {
    error.value = errorMessage(e)
  }
}
function show(where: '产物' | '日志') {
  tab.value = where
  emit('close')
}
</script>
<template>
  <Modal title="恢复建议" class="recovery" :close-locked="creating" @close="emit('close')">
    <template v-if="info">
      <div class="overview summary-strip">
        <strong>
          <TriangleAlert :size="16" />
          {{ info.title }}
        </strong>
        <p>{{ info.help }}</p>
        <small>
          {{ stages[info.stage || run.stage] ?? '任务' }} · 已完成 {{ progress }} /
          {{ run.plan.total_steps }} 步
          <template v-if="progress && run.plan.steps_per_epoch">
            · 第 {{ Math.ceil(progress / run.plan.steps_per_epoch) }} 轮
          </template>
        </small>
        <details v-if="info.evidence">
          <summary>{{ run.status === 'stopped' ? '停止原因' : '错误原文' }}</summary>
          <code>{{ info.evidence }}</code>
        </details>
      </div>
      <template v-if="run.status !== 'succeeded'">
        <fieldset :disabled="creating">
          <legend>选择新草稿的起点</legend>
          <small v-if="fileError || folderProblem(data)" class="unavailable">
            {{ fileError || folderProblem(data) }} 仍可复制原工作流。
          </small>
          <small v-else-if="info.resume_check?.skipped.length" class="unavailable">
            第 {{ info.resume_check.skipped.slice(0, 5).join('、') }} 步{{
              info.resume_check.skipped.length > 5 ? '等' : ''
            }}检查点缺失或校验失败，已跳过。
          </small>
          <label v-if="files.resume">
            <input type="radio" v-model="mode" value="state" />
            <span>
              从第 {{ files.resume.step }} 步续训
              <small v-if="info.resume_check">
                文件已重新核验 · 剩余 {{ run.plan.total_steps - files.resume.step }} 步
                <template v-if="progress > files.resume.step">
                  · 将重做 {{ progress - files.resume.step }} 步
                </template>
              </small>
              <small>保留优化器、随机状态与原目标。预检会核对数据、底模和训练设置。</small>
            </span>
          </label>
          <small v-else-if="!fileError && !folderProblem(data)">没有可继续原计划的完整检查点。</small>
          <label v-if="files.weight">
            <input type="radio" v-model="mode" value="weights" />
            <span>
              用第 {{ files.weight.step }} 步{{ files.weight.ema ? ' EMA ' : '' }}权重初始化
              <small>从第 0 步重新建立优化器，可调整学习率及显存设置。</small>
            </span>
          </label>
          <label>
            <input type="radio" v-model="mode" value="copy" />
            <span>
              复制原工作流
              <small>沿用当时的训练起点，适合改选目录或修复引用。</small>
            </span>
          </label>
        </fieldset>
        <div v-if="actions.length > 1" class="adjustment">
          <strong>可选调整</strong>
          <ParamSelect
            aria-label="选择一项调整"
            :disabled="creating || conflict"
            :value="option"
            @change="option = Number(($event.target as HTMLSelectElement).value)"
          >
            <option v-for="(item, n) in actions" :key="item.key" :value="n">
              {{ item.label.split(/[，。]/)[0] }}
            </option>
          </ParamSelect>
        </div>
        <label v-if="change" class="change">
          <input type="checkbox" v-model="apply" :disabled="creating || conflict" />
          <span>
            {{ change.label }}
            <small v-if="conflict">完整续训需要保留此设置。建议先核对可用资源，或选用权重初始化。</small>
            <code v-else-if="change.key === 'runtime.cache_dir'">{{ change.value }}</code>
          </span>
        </label>
        <p class="safe">
          <ShieldCheck :size="15" />
          仅创建新草稿。预检不会下载模型、启动训练或改写历史。
        </p>
      </template>
    </template>
    <span v-else-if="!error">正在核对任务记录…</span>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <template #footer>
      <button :disabled="creating" @click="show('日志')">查看日志</button>
      <button v-if="run.status === 'succeeded'" class="primary" @click="show('产物')">查看产物</button>
      <template v-else>
        <button class="outline" :disabled="locked" @click="draft(false)">仅创建草稿</button>
        <button class="primary" :disabled="locked" @click="draft(true)">
          创建草稿并预检
          <ArrowRight :size="15" />
        </button>
      </template>
    </template>
  </Modal>
</template>
<style scoped>
.adjustment {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.adjustment select {
  flex: 1;
  min-width: 160px;
  max-width: 100%;
}
.recovery .unavailable {
  color: var(--error);
}
.recovery {
  width: min(550px, 96vw);
  color: var(--fg);
  line-height: 1.55;
}
.overview {
  padding: 12px 16px;
}
strong,
.safe {
  display: flex;
  align-items: center;
  gap: 7px;
  color: var(--a);
}
p {
  margin: 5px 0;
}
code {
  display: block;
  overflow-wrap: anywhere;
  font-family: var(--mono);
  font-size: 12px;
  user-select: text;
}
summary {
  cursor: pointer;
  color: var(--muted);
}
fieldset {
  border: 0;
  padding: 0;
  margin: 16px 0 10px;
  min-width: 0;
}
legend {
  font-weight: 650;
  padding: 0 0 6px;
}
label {
  cursor: pointer;
  display: flex;
  gap: 8px;
  align-items: flex-start;
  padding: 8px 10px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  margin-top: 8px;
}
label:has(:checked) {
  background: var(--active);
  border-color: var(--a);
}
.recovery fieldset label input[type='radio'],
.recovery label input[type='checkbox'] {
  flex: 0 0 15px;
  min-width: 15px;
  max-width: 15px;
  padding: 0;
  width: 15px;
  height: 15px;
  margin: 3px 0 0;
  accent-color: var(--a);
}
label span {
  flex: 1;
  min-width: 0;
}
small {
  display: block;
  color: var(--muted);
}
.safe {
  margin: 12px 0 0;
  font-size: 13px;
}
.change:has(:disabled) {
  color: var(--muted);
  cursor: default;
}
</style>
