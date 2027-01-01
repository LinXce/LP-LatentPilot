<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, nextTick, ref } from 'vue'
import { CopyPlus, ChevronRight } from '@lucide/vue'
import { notify } from '../client'
import { doc, openPage, readonly } from '../flow/editor'
import { hasRejectedInput } from '../flow/preflight'
import { trialCopy, trialPlan } from '../flow/trial'
import { errorMessage } from '../format'
import { prepareOpen } from './setup'

const props = defineProps<{ target: string; invalid: boolean }>()
const plan = computed(() => trialPlan(doc.value, props.target))
const steps = ref(plan.value.staged ? 1 : 3)
const sampling = ref(false)
const withoutState = ref(false)
const prompt = ref(plan.value.first.prompt)
const error = ref('')
const total = computed(() => steps.value * plan.value.stages)
const available = computed(
  () =>
    !readonly.value &&
    !props.invalid &&
    (!plan.value.state || withoutState.value) &&
    (!sampling.value || prompt.value.trim()) &&
    Number.isSafeInteger(steps.value) &&
    steps.value >= 1 &&
    steps.value <= 4,
)
async function create() {
  if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
  await nextTick()
  if (!available.value || !prepareOpen.value) return
  try {
    if (hasRejectedInput(props.target)) throw Error(tx('请先修正当前训练分支中未生效的输入'))
    const copy = trialCopy(doc.value, props.target, {
      steps: steps.value,
      withoutState: withoutState.value,
      sample: sampling.value ? { ...plan.value.first, prompt: prompt.value } : undefined,
    })
    const n = total.value
    prepareOpen.value = false
    openPage(copy)
    notify(tx('已打开 {0} 步试跑副本。核对后点击「预检并运行」，原页签已保留。', n))
  } catch (e) {
    error.value = errorMessage(e)
  }
}
</script>
<template>
  <details class="trial">
    <summary>
      <ChevronRight :size="15" />
      <strong>{{ tx('短程试跑') }}</strong>
      <span>{{ tx('新页签 · 真实更新与保存') }}</span>
    </summary>
    <div class="trial-options">
      <p>
        {{
          tx(
            '只复制当前训练分支。沿用数据、精度、训练层和基础学习率，关闭预热与调度，结束时保存权重和续训检查点。输出名称加上 trial- 前缀。',
          )
        }}
      </p>
      <div class="row">
        <label>
          {{ plan.staged ? tx('每阶段步数') : tx('试跑步数') }}
          <input type="number" min="1" max="4" step="1" v-model.number="steps" />
        </label>
        <span v-if="plan.staged">{{ tx('{0} 个阶段，共 {1} 步', plan.stages, total) }}</span>
        <label>
          <input type="checkbox" v-model="sampling" />
          {{ tx('结束时采样 1 张') }}
        </label>
      </div>
      <template v-if="sampling">
        <label class="prompt">
          {{ tx('采样提示词 · {0} × {1} · {2} 步', plan.first.width, plan.first.height, plan.sampleSteps) }}
          <textarea
            v-model="prompt"
            rows="2"
            :aria-label="tx('试跑采样提示词')"
            :placeholder="tx('填写一条提示词，可在副本中修改尺寸和采样设置')"
          ></textarea>
          <span v-if="plan.positiveOnly">{{ tx('未填写负向提示词，试跑使用引导系数 1。') }}</span>
        </label>
      </template>
      <label v-if="plan.state" class="attention">
        <input type="checkbox" v-model="withoutState" />
        {{ tx('严格续训需沿用原计划。同意在试跑副本移除续训起点，从底模开始，不验证原检查点。') }}
      </label>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <div class="row end">
        <span>{{ tx('创建后仍需预检和确认，不会自动入队。') }}</span>
        <button class="outline" :disabled="!available" @click="create">
          <CopyPlus :size="14" />
          {{ tx('创建试跑副本') }}
        </button>
      </div>
    </div>
  </details>
</template>
<style scoped>
.trial {
  margin-top: 14px;
  border: 1px solid var(--line);
  border-radius: var(--radius-menu);
  font-size: 13px;
  line-height: 1.5;
}
summary,
.row,
.row label {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
summary {
  list-style: none;
  color: var(--a);
  padding: 10px;
  cursor: pointer;
  background: var(--tint-bg);
}
summary span,
.row span,
.trial-options p:not(.error) {
  color: var(--muted);
}
.trial[open] summary svg {
  transform: rotate(90deg);
}
.trial-options {
  display: grid;
  gap: 12px;
  padding: 12px;
}
.trial-options p {
  margin: 0;
}
.row {
  gap: 14px;
}
.row input[type='number'] {
  width: 70px;
  min-width: 0;
}
.row label,
.attention {
  cursor: pointer;
}
.prompt {
  display: grid;
  gap: 4px;
}
.prompt textarea {
  width: 100%;
  min-width: 0;
  resize: vertical;
}
.attention {
  color: var(--warn);
}
.end {
  justify-content: space-between;
}
.end button {
  margin-left: auto;
}
</style>
