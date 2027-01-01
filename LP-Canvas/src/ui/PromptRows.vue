<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { nextTick } from 'vue'
import { ArrowDown, ArrowUp, ArrowLeftRight, Plus, Trash2 } from '@lucide/vue'
import { useNodePrompts } from '../prompts/useNodePrompts'
import PromptTools from '../prompts/PromptTools.vue'
import { trackDraftInput } from '../flow/draftInput'
import {
  clearRejection,
  fieldInput,
  fieldKeydown,
  rejectField,
  rejection,
  setPromptList,
} from '../flow/fields'
import { promptKey, promptError } from '../flow/promptRows'
import type { Block, PromptRow, PromptList, Value } from '../flow/types'

const props = defineProps<{ node: Block; value: Value; disabled: boolean; controlId: string }>()
const {
  structured,
  fields,
  rows,
  upgrade,
  locked,
  defaults,
  images,
  issue,
  negativeLocked,
  negative,
  applyPrompts,
} = useNodePrompts(props)
const axes = ['width', 'height'] as const
const id = (i: number) => props.controlId + (i ? '-' + i : '')

function write(list: PromptList, remap?: (row: number) => number) {
  issue.value = ''
  if (!locked.value) setPromptList(props.node, list, remap)
}
function update(i: number, changes: Partial<PromptRow>) {
  for (const axis of axes) {
    if (axis in changes) clearRejection(props.node, promptKey, { row: i, axis })
  }
  const list = rows.value.slice()
  const row = { ...images.value[i], ...changes }
  // Existing text-only entries inherit the sampling node's dimensions until edited.
  list[i] = !structured.value || (typeof list[i] === 'string' && 'prompt' in changes) ? row.prompt : row
  write(list)
}
function changeSize(i: number, axis: 'width' | 'height', event: Event) {
  const input = event.target as HTMLInputElement
  const value = input.valueAsNumber
  const error = promptError({ ...images.value[i], prompt: '_', [axis]: value }, fields.value)
  if (error) {
    rejectField(props.node, promptKey, error, input.value, { row: i, axis })
    input.value = String(images.value[i][axis])
    return
  }
  if (value === images.value[i][axis]) return clearRejection(props.node, promptKey, { row: i, axis })
  update(i, { [axis]: value })
}
async function add() {
  const list = rows.value.slice()
  const previous = images.value.at(-1)!
  if (!list.length || !previous.prompt.trim()) {
    issue.value = tx('请先填写这一项的提示词。')
    document.getElementById(id(Math.max(0, list.length - 1)))?.focus()
    return
  }
  list.push(structured.value ? { ...previous, prompt: '' } : '')
  write(list)
  await nextTick()
  document.getElementById(id(list.length - 1))?.focus()
}
function move(i: number, to: number) {
  const list = rows.value.slice()
  list.splice(to, 0, ...list.splice(i, 1))
  write(list, (row) => (row === i ? to : row === to ? i : row))
}
function remove(i: number) {
  write(
    rows.value.filter((_, n) => n !== i),
    (row) => (row === i ? -1 : row > i ? row - 1 : row),
  )
}
</script>
<template>
  <div class="prompt-list">
    <PromptTools
      v-if="structured && ['prompts', 'sample'].includes(node.kind)"
      :rows="images"
      :negative="negative"
      :negative-locked="negativeLocked"
      :size="defaults"
      :disabled="locked"
      :apply="applyPrompts"
    />
    <small v-if="upgrade" role="status">
      {{ tx('当前引擎不支持逐张设置尺寸。请更新引擎后编辑此列表。') }}
    </small>
    <div v-for="(row, i) in images" :key="i" class="prompt-row inset-panel">
      <div class="prompt-heading">
        <label :for="id(i)">{{ tx('提示词 {0}', i + 1) }}</label>
        <button
          v-if="rows.length > 1"
          :aria-label="tx('上移提示词 {0}', i + 1)"
          :disabled="locked || !i"
          @click="move(i, i - 1)"
        >
          <ArrowUp :size="14" />
        </button>
        <button
          v-if="rows.length > 1"
          :aria-label="tx('下移提示词 {0}', i + 1)"
          :disabled="locked || i === rows.length - 1"
          @click="move(i, i + 1)"
        >
          <ArrowDown :size="14" />
        </button>
        <button
          :aria-label="tx('移除提示词 {0}', i + 1)"
          :disabled="locked || !rows.length"
          @click="remove(i)"
        >
          <Trash2 :size="14" />
        </button>
      </div>
      <textarea
        :id="id(i)"
        :aria-label="tx('采样提示词 {0}', i + 1)"
        rows="3"
        :value="row.prompt"
        :placeholder="tx('输入画面描述，每项生成一张图')"
        :disabled="locked"
        @input="trackDraftInput"
        @change="update(i, { prompt: ($event.target as HTMLTextAreaElement).value })"
      />
      <div v-if="structured || upgrade" class="prompt-size">
        <template v-for="axis in axes" :key="axis">
          <button
            v-if="axis === 'height'"
            :aria-label="tx('交换图片 {0} 宽高', i + 1)"
            :title="tx('交换宽高')"
            :disabled="locked || row.width === row.height"
            @click="update(i, { width: row.height, height: row.width })"
          >
            <ArrowLeftRight :size="14" />
          </button>
          <label>
            {{ axis === 'width' ? tx('宽') : tx('高') }}
            <input
              type="number"
              :aria-label="tx('图片 {0}{1}', i + 1, axis === 'width' ? tx(' 宽度') : tx(' 高度'))"
              :value="row[axis]"
              :data-prompt-cell="i + axis"
              :aria-invalid="rejection(node, promptKey, { row: i, axis }) ? true : undefined"
              @input="fieldInput($event, node, promptKey, row[axis], { row: i, axis })"
              @keydown="fieldKeydown($event, node, promptKey, row[axis], { row: i, axis })"
              :min="fields['sample.' + axis].minimum ?? 64"
              :max="fields['sample.' + axis].maximum ?? 2048"
              :step="fields['sample.' + axis].multiple_of ?? 16"
              :disabled="locked"
              @change="changeSize(i, axis, $event)"
            />
          </label>
        </template>
      </div>
      <small v-if="structured && typeof rows[i] === 'string'">
        {{ tx('沿用采样默认尺寸，修改宽高可单独指定。') }}
      </small>
    </div>
    <p v-if="issue" role="alert" class="error">{{ issue }}</p>
    <button v-if="!locked" class="outline" @click="add">
      <Plus :size="14" />
      {{ tx('添加提示词') }}
    </button>
  </div>
</template>
<style scoped>
.prompt-list,
.prompt-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 8px;
}
.prompt-row {
  padding: 8px;
  background: var(--surface);
}
.prompt-row:focus-within {
  border-color: var(--a);
}
.prompt-heading,
.prompt-size,
.prompt-size label {
  display: flex;
  align-items: center;
  color: var(--sub);
  font-size: 12px;
  gap: 5px;
}
.prompt-heading label {
  margin-right: auto;
}
.prompt-row button {
  padding: 4px;
  color: var(--a);
}
.prompt-size label {
  flex: 1;
  min-width: 0;
}
.prompt-size label input {
  min-width: 0;
  padding-inline: 5px;
}
.prompt-row textarea {
  resize: vertical;
  line-height: 1.6;
}
.prompt-list .outline {
  padding: 7px 10px;
}
.prompt-row small {
  color: var(--sub);
  font-size: 12px;
}
</style>
