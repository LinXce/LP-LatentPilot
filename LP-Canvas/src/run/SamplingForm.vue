<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import ComparisonStrengths from './ComparisonStrengths.vue'
import { computed, ref } from 'vue'
import { Plus, Trash2, Shuffle, SlidersHorizontal, TextCursorInput } from '@lucide/vue'
import ParamSelect from '../ui/ParamSelect.vue'
import PromptTools from '../prompts/PromptTools.vue'
import type { ApplyPrompts } from '../prompts/templates'
import type { Artifact } from './protocol'
import type { PromptRow } from '../flow/types'
import type { LocalDraft, SamplingDraft } from './samplingSession'
import SamplingModel from './SamplingModel.vue'
import LocalAdapters from './LocalAdapters.vue'
import SamplingLayout from './SamplingLayout.vue'
import { fileLabel } from './trialPlan'
const props = defineProps<{
  draft: SamplingDraft
  local?: LocalDraft
  files: Artifact[]
  saved: PromptRow[]
  single: boolean
  base: boolean
}>()
defineEmits<{ models: [] }>()
const activePrompt = ref(0)
const current = computed(() =>
  props.single ? 0 : Math.min(activePrompt.value, sample.value.prompts.length - 1),
)
function randomSeed() {
  const bits = crypto.getRandomValues(new Uint32Array(1))[0]
  sample.value.seed = Math.min(2 ** 32 - sample.value.prompts.length, bits)
}
const sample = computed(() => props.draft.sample)
const prompts = computed(() => (props.single ? sample.value.prompts.slice(0, 1) : sample.value.prompts))
const applyPrompts: ApplyPrompts = (set, append) => {
  const s = sample.value
  if (set.rows.length) {
    if (props.single) {
      s.prompts.splice(0, 1, set.rows[0])
    } else {
      const previous = append ? s.prompts.filter((row) => row.prompt.trim()) : []
      if (previous.length + set.rows.length > 64) return false
      s.prompts = [...previous, ...set.rows]
      activePrompt.value = previous.length
    }
  }
  if (!append && set.negative !== undefined) s.negative_prompt = set.negative
  return true
}
function add() {
  sample.value.prompts.push({ ...sample.value.prompts.at(-1)!, prompt: '' })
  activePrompt.value = sample.value.prompts.length - 1
}
</script>

<template>
  <SamplingLayout :current="current" :prompts="prompts">
    <template v-if="local">
      <SamplingModel :draft="local" @models="$emit('models')" />
      <LocalAdapters :draft="local" :single="single" />
    </template>
    <section v-else class="weight-panel">
      <template v-if="single">
        <h3>{{ tx('采样权重') }}</h3>
        <ParamSelect
          :aria-label="tx('采样权重')"
          :value="draft.asset"
          @change="draft.asset = ($event.target as HTMLSelectElement).value"
        >
          <option
            v-if="draft.asset && !files.some((f) => f.id === draft.asset)"
            disabled
            :value="draft.asset"
          >
            {{ tx('权重已失效，请重新选择') }}
          </option>
          <option v-if="base" value="">{{ tx('仅使用底模') }}</option>
          <option v-for="item in files" :key="item.id" :value="item.id" :title="item.path">
            {{ fileLabel(item) }}
          </option>
        </ParamSelect>
        <label v-if="draft.asset" class="entry-label">
          {{ tx('权重强度') }}
          <input type="number" min="-100" max="100" step="0.1" v-model.number="draft.strength" />
        </label>
        <p>
          {{
            draft.asset
              ? tx('仅生成一张样图。可切换到「权重对比」查看多组效果。')
              : tx('只使用这次训练的本地底模，不加载导出的权重。')
          }}
        </p>
      </template>
      <template v-else>
        <h3>{{ tx('对比权重') }}</h3>
        <div class="weight-choices scroll">
          <label v-for="item in files" :key="item.id" :title="item.path">
            <input type="checkbox" v-model="draft.ids" :value="item.id" />
            {{ fileLabel(item) }}
          </label>
        </div>
        <ComparisonStrengths :draft="draft" />
      </template>
    </section>
    <section>
      <div class="row prompt-actions">
        <h3>
          <TextCursorInput :size="16" />
          {{ tx('提示词与尺寸') }}
        </h3>
        <PromptTools
          :rows="prompts"
          :negative="sample.negative_prompt"
          :single="single"
          :max-rows="64"
          :apply="applyPrompts"
        />
        <template v-if="!single">
          <button
            class="outline"
            v-if="saved.length > 1"
            @click="sample.prompts = saved.map((row) => ({ ...row }))"
          >
            {{ tx('使用原计划 {0} 条', saved.length) }}
          </button>
          <button class="outline" @click="add" :disabled="sample.prompts.length >= 64">
            <Plus :size="14" />
            {{ tx('添加提示词') }}
          </button>
        </template>
      </div>
      <div v-for="(row, i) in prompts" :key="i" class="prompt" @focusin="activePrompt = i">
        <textarea
          :rows="single ? 3 : 2"
          v-model="row.prompt"
          maxlength="16384"
          :placeholder="tx('输入正向提示词，描述想要的画面')"
          :aria-label="single ? tx('正向提示词') : tx('对比提示词 {0}', i + 1)"
        />
        <div class="row">
          <label>
            {{ tx('宽') }}
            <input
              type="number"
              min="64"
              max="2048"
              v-model.number="row.width"
              :aria-label="tx('宽度 {0}', i + 1)"
            />
          </label>
          <label>
            {{ tx('高') }}
            <input
              type="number"
              min="64"
              max="2048"
              v-model.number="row.height"
              :aria-label="tx('高度 {0}', i + 1)"
            />
          </label>
          <small v-if="!single">{{ tx('种子 {0}', Number(sample.seed) + i) }}</small>
          <button
            v-if="prompts.length > 1"
            @click="sample.prompts.splice(i, 1)"
            :title="tx('移除此提示词')"
            :aria-label="tx('移除提示词 {0}', i + 1)"
          >
            <Trash2 :size="15" />
          </button>
        </div>
      </div>
      <label v-if="sample.guidance > 1" class="entry-label">
        {{ tx('负向提示词') }}
        <textarea
          rows="2"
          v-model="sample.negative_prompt"
          maxlength="16384"
          :placeholder="tx('不希望出现在画面中的内容')"
        />
      </label>
    </section>
    <section class="settings-row">
      <h3>
        <SlidersHorizontal :size="16" />
        {{ tx('采样设置') }}
      </h3>
      <label v-if="local" class="device-choice">
        {{ tx('设备') }}
        <ParamSelect
          :aria-label="tx('采样设备')"
          :value="local.device"
          @change="local.device = ($event.target as HTMLSelectElement).value === 'cpu' ? 'cpu' : 'cuda'"
        >
          <option value="cuda">CUDA</option>
          <option value="cpu">CPU</option>
        </ParamSelect>
      </label>
      <div class="params">
        <label>
          {{ single ? tx('种子') : tx('起始种子') }}
          <input type="number" min="0" max="4294967295" v-model.number="sample.seed" />
        </label>
        <button
          class="shuffle"
          :aria-label="tx('随机种子')"
          :title="tx('随机生成一个新种子')"
          @click="randomSeed"
        >
          <Shuffle :size="14" />
        </button>
        <label class="steps">
          {{ tx('采样步数') }}
          <input type="number" min="1" max="200" v-model.number="sample.steps" />
        </label>
        <label>
          {{ tx('引导系数') }}
          <input type="number" min="1" max="30" step="0.1" v-model.number="sample.guidance" />
        </label>
      </div>
      <p v-if="sample.guidance <= 1">{{ tx('引导系数大于 1 时可设置负向提示词。') }}</p>
    </section>
  </SamplingLayout>
</template>

<style scoped>
section {
  padding: 16px 0;
}
section + section {
  border-top: 1px solid var(--line);
}
.settings-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.settings-row > p {
  margin: 0;
}
.device-choice {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 12px;
  color: var(--muted);
}
.device-choice select {
  color: var(--fg);
  font-size: 12px;
  width: auto;
  min-height: 28px;
  padding-block: 3px;
}
.shuffle {
  color: var(--a);
  height: 35px;
  border: 1px solid var(--line);
  background: var(--panel);
}
h3 svg {
  color: var(--muted);
}
h3 {
  display: flex;
  align-items: center;
  gap: 8px;
}
section {
  min-width: 0;
}
h3 {
  font-size: 14px;
  margin: 0 auto 0 0;
}
.weight-panel h3,
.prompt-actions {
  flex-wrap: wrap;
  min-height: 24px;
  display: flex;
  align-items: center;
  margin-bottom: 8px;
}
.weight-panel {
  padding-block: 12px;
}
.weight-panel + section {
  padding-top: 12px;
}
.weight-choices {
  max-height: max(132px, 34dvh);
  border-radius: var(--radius);
  border: 1px solid var(--line);
  overflow: auto;
  background: var(--surface);
}
.weight-choices label {
  display: flex;
  gap: 8px;
  padding: 9px;
  align-items: center;
  cursor: pointer;
  font-size: 13px;
}
.weight-choices label:has(:checked) {
  background: var(--active);
  color: var(--a);
}
input[type='checkbox'] {
  flex: none;
  width: 15px;
  height: 15px;
  margin: 0;
  accent-color: var(--a);
}
.row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.row label {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--muted);
  font-size: 13px;
}
.row button,
small {
  font-size: 13px;
}
small {
  color: var(--muted);
}
.entry-label,
.params label {
  min-width: 0;
  display: grid;
  gap: 8px;
  font-size: 13px;
}
.entry-label {
  margin: 8px 0 0;
}
.entry-label input,
select,
textarea,
.params input {
  width: 100%;
  min-width: 0;
}
textarea {
  resize: vertical;
  display: block;
  line-height: 1.65;
}
.prompt {
  margin-bottom: 6px;
}
.prompt + .prompt {
  padding-top: 16px;
  border-top: 1px solid var(--line);
}
.prompt .row {
  margin-top: 8px;
}
.prompt .row input {
  width: 6em;
}
.prompt button {
  margin-left: auto;
  color: var(--error);
}
.params {
  display: grid;
  grid-template-columns: 1.4fr 32px 1fr 1fr;
  align-items: end;
  width: 100%;
  gap: 8px;
}
@container (max-width:680px) {
  .weight-panel {
    padding: 10px 12px;
    border-right: 0;
    border-bottom: 1px solid var(--line);
    width: 100%;
  }
  .weight-choices {
    max-height: 132px;
  }
  .params {
    grid-template-columns: 1.3fr 28px 1fr 1fr;
    gap: 5px;
  }
  .weight-panel h3 {
    min-height: 0;
    margin: 0 0 8px;
  }
  .weight-panel p {
    margin-bottom: 0;
  }
}
</style>
