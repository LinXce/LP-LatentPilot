<script setup lang="ts">
import { epochAt, epochEnd } from '../flow/dataTimeline'
import { engineMessage } from '../i18n/engine.ts'
import { tx } from '../i18n/core.ts'
import { computed, onMounted, ref, shallowRef, defineAsyncComponent } from 'vue'
import { BookMarked, Camera, Pause, Play, Save, Flag, CirclePause } from '@lucide/vue'
import { canUsePresets } from '../flow/presetActions'
import type { PromptSet } from '../prompts/templates'
import Modal from '../ui/Modal.vue'
import { api, online } from '../client'
import { requestSnapshot } from './history'
import { actionPending, lost, target, tab } from './state'
import { refresh } from './monitor'
import { currentStep, type Run, type Snapshot } from './protocol'

const props = defineProps<{ runId: string }>()
const emit = defineEmits<{ close: [] }>()
const row = computed(() => (target.value?.id === props.runId ? target.value : undefined))
const state = computed(() => row.value?.live)
const active = computed(
  () =>
    !!row.value &&
    row.value.status === 'running' &&
    row.value.stage === 'train' &&
    online.value &&
    !lost.value,
)
const disabled = computed(() => !active.value || actionPending.value || !!state.value?.pending)
const step = computed(() => (row.value ? Math.max(currentStep(row.value), state.value?.step ?? 0) : 0))
const total = computed(() => row.value?.plan.total_steps || 0)
const epoch = computed(() => (row.value ? epochAt(row.value.plan, step.value + 1) : 1))
const stopHere = computed(() => (row.value ? epochEnd(row.value.plan, epoch.value) : 0))
const requested = ref<number>()
const end = computed(() => (row.value ? epochEnd(row.value.plan, requested.value ?? epoch.value) : 0))
const valid = computed(
  () =>
    Number.isSafeInteger(requested.value ?? epoch.value) &&
    (requested.value ?? epoch.value) >= epoch.value &&
    (requested.value ?? epoch.value) <= (row.value?.plan.total_epochs || 0) &&
    end.value > step.value &&
    end.value < total.value,
)
const park = ref(false),
  prompt = ref(''),
  error = ref('')
const record = shallowRef<Snapshot>()
const shelf = ref(false)
const PromptShelf = defineAsyncComponent(() => import('../prompts/PromptShelf.vue'))
function choosePrompt(set: PromptSet) {
  if (disabled.value || !set.rows[0]?.prompt.trim() || set.rows[0].prompt.length > 16384) return false
  prompt.value = set.rows[0].prompt
  return true
}
const settings = computed(() => record.value?.config.sample)
const planned = computed(() => (Array.isArray(settings.value?.prompts) ? settings.value.prompts.length : 0))
const firstSize = computed(() => {
  const p = settings.value,
    first = Array.isArray(p?.prompts) ? p.prompts[0] : undefined
  const row = first && typeof first === 'object' && 'width' in first ? first : p
  return row?.width + ' × ' + row?.height
})
onMounted(async () => {
  try {
    record.value = await requestSnapshot(props.runId)
  } catch {
    error.value = tx('未获取到采样配置，请重新打开训练控制。')
  }
})
async function send(action: string, extra: Record<string, string | number> = {}) {
  if (disabled.value) return
  error.value = ''
  actionPending.value = true
  try {
    await api<Run>(
      '/runs/' + props.runId + '/live',
      { action, revision: state.value?.revision ?? 0, ...extra },
      false,
      AbortSignal.timeout(12000),
    )
    if (action === 'park') emit('close')
  } catch (e) {
    error.value = e instanceof Error ? e.message : tx('请重新核对任务状态')
  } finally {
    actionPending.value = false
    await refresh(true)
  }
}
function samples() {
  tab.value = '样图'
  emit('close')
}
</script>
<template>
  <Modal :title="tx('训练控制')" class="live-dialog" :close-locked="actionPending" @close="emit('close')">
    <template v-if="row">
      <div class="live-summary">
        <strong>{{ row.name }}</strong>
        <span>{{ tx('第 {0} / {1} 步', step, total) }}</span>
      </div>
      <div v-if="!active" class="warning">{{ tx('任务已变更或连接中断，请返回队列核对。') }}</div>
      <template v-else-if="park">
        <p>
          {{
            tx(
              '保存当前权重和续训检查点后结束本次运行，并暂停后续出队。确认检查点可用后，可在「产物」中创建续训草稿。',
            )
          }}
        </p>
        <p class="warning">{{ tx('这会释放训练占用的显存。仅需短暂停顿时，请使用「暂停训练」。') }}</p>
      </template>
      <template v-else>
        <p class="feedback summary-strip" role="status">
          {{
            state?.message
              ? engineMessage(state.message)
              : tx('操作将在一次完整更新、验证或采样结束后执行。')
          }}
        </p>
        <div class="actions">
          <button class="primary" :disabled="disabled" @click="send(state?.paused ? 'continue' : 'pause')">
            <component :is="state?.paused ? Play : Pause" :size="15" />
            {{ state?.paused ? tx('继续训练') : tx('暂停训练') }}
          </button>
          <button class="outline" :disabled="disabled || !row.progress" @click="park = true">
            <CirclePause :size="15" />
            {{ tx('保存并暂停') }}
          </button>
          <button class="outline" :disabled="disabled" @click="send('save')">
            <Save :size="15" />
            {{ tx('立即保存') }}
          </button>
        </div>
        <small>{{ tx('暂停训练会保留显存。立即保存同时写入权重和续训检查点，同一步只保存一次。') }}</small>
        <section>
          <strong>
            <Camera :size="15" />
            {{ tx('临时采样') }}
            <button
              class="outline"
              :disabled="disabled || !canUsePresets"
              aria-haspopup="dialog"
              @click="shelf = true"
            >
              <BookMarked :size="14" />
              {{ tx('从提示词库选择') }}
            </button>
          </strong>
          <textarea
            v-model="prompt"
            rows="2"
            :aria-label="tx('临时提示词')"
            maxlength="16384"
            :placeholder="planned ? tx('留空时使用已设置的采样提示词') : tx('填写本次采样的提示词')"
          ></textarea>
          <small v-if="settings">
            {{
              tx(
                '{0}{1} {2}每张 {3} 步',
                prompt.trim()
                  ? tx('临时提示词只生成 1 张，使用 CPU 编码，不写入工作流。')
                  : tx('已设置 {0} 条采样提示词。', planned),
                planned ? tx('沿用采样设置。') : tx('引导系数为 1。'),
                prompt.trim() || planned === 1 ? firstSize + ' · ' : '',
                settings.steps,
              )
            }}
          </small>
          <div class="actions">
            <button
              class="outline"
              :disabled="disabled || !settings || (!prompt.trim() && !planned)"
              @click="send('sample', { prompt: prompt.trim() })"
            >
              {{
                tx(
                  '立即采样{0}',
                  planned || prompt.trim() ? tx(' · {0} 张', prompt.trim() ? 1 : planned) : '',
                )
              }}
            </button>
            <button @click="samples">{{ tx('查看样图') }}</button>
          </div>
        </section>
        <section>
          <strong>
            <Flag :size="15" />
            {{ tx('提前停止') }}
          </strong>
          <div class="actions">
            <button
              class="outline"
              :disabled="disabled || stopHere >= total"
              @click="send('stop_at', { step: stopHere })"
            >
              {{ tx('本轮结束后停止') }}
            </button>
            <label>
              {{ tx('第') }}
              <input
                v-model.number="requested"
                :aria-label="tx('停止轮次')"
                type="number"
                :min="epoch"
                :max="row.plan.total_epochs"
                :placeholder="String(epoch)"
              />
              {{ tx('轮') }}
            </label>
            <button class="outline" :disabled="disabled || !valid" @click="send('stop_at', { step: end })">
              {{ tx('设定停止') }}
            </button>
          </div>
          <div v-if="state?.stop_step" class="actions">
            {{ tx('第 {0} 步后保存并停止', state.stop_step) }}
            <button class="outline" :disabled="disabled" @click="send('clear')">
              {{ tx('取消提前停止') }}
            </button>
          </div>
          <small v-else>
            {{
              tx('原计划共 {0} 轮。提前停止会保留原学习率计划，后续任务照常出队。', row.plan.total_epochs)
            }}
          </small>
        </section>
      </template>
    </template>
    <p v-else>{{ tx('当前任务已变化，请重新选择。') }}</p>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <template #footer>
      <template v-if="park && active">
        <button @click="park = false" :disabled="actionPending">{{ tx('返回') }}</button>
        <button class="primary" :disabled="disabled" @click="send('park')">
          {{ tx('确认保存并暂停') }}
        </button>
      </template>
      <button v-else class="outline" @click="emit('close')" :disabled="actionPending">
        {{ tx('返回监视器') }}
      </button>
    </template>
  </Modal>
  <Teleport to="body" v-if="shelf">
    <PromptShelf single negative-locked :apply="choosePrompt" live @close="shelf = false" />
  </Teleport>
</template>
<style scoped>
.live-dialog {
  width: min(530px, 96vw);
}
.live-summary,
.actions,
strong {
  display: flex;
  align-items: center;
  gap: 8px;
}
.live-summary {
  justify-content: space-between;
  flex-wrap: wrap;
}
.live-summary strong {
  overflow-wrap: anywhere;
  min-width: 0;
}
.live-summary span {
  color: var(--a);
  font-family: var(--mono);
}
.feedback {
  padding: 8px 12px;
}
.actions {
  flex-wrap: wrap;
  margin: 10px 0;
}
section {
  margin-top: 16px;
  border-top: 1px solid var(--line);
  padding-top: 13px;
}
.live-dialog small {
  color: var(--muted);
  display: block;
  white-space: normal;
  line-height: 1.6;
  overflow-wrap: anywhere;
}
.live-dialog section strong {
  flex-wrap: wrap;
}
textarea {
  width: 100%;
  margin: 10px 0 5px;
  resize: vertical;
}
label input[type='number'] {
  width: 6.5em;
}
</style>
