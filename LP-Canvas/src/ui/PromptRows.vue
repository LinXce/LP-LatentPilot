<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import { ArrowDown, ArrowUp, ArrowLeftRight, Plus, Trash2 } from '@lucide/vue'
import { doc } from '../flow/editor'
import { snapshot } from '../client'
import { fieldsFor, setField } from '../flow/fields'
import { branchIndex } from '../flow/branches'
import { effective } from '../flow/modules'
import { promptKey, promptError, promptList } from '../flow/promptRows'
import type { Block, PromptRow, PromptList, Value } from '../flow/types'

const props = defineProps<{ node: Block; value: Value; disabled: boolean; controlId: string }>()
const structured = computed(() => snapshot.value.capabilities.features.includes('prompt_sizes'))
const fields = computed(() => fieldsFor(props.node))
const rows = computed(() => promptList(props.value))
const upgrade = computed(() => !structured.value && rows.value.some((r) => typeof r !== 'string'))
const locked = computed(() => props.disabled || upgrade.value)
const parent = computed(() => {
  const index = branchIndex(doc.value)
  const target = index.outgoing.get(props.node.id)?.find((e) => e.port === 'prompts')?.target
  return (target && index.byId.get(target)) || props.node
})
const defaults = computed(() => {
  const config = effective(doc.value, parent.value)
  return {
    width: Number(config['sample.width'] ?? fields.value['sample.width']?.default ?? 1024),
    height: Number(config['sample.height'] ?? fields.value['sample.height']?.default ?? 1024),
  }
})
const images = computed(() =>
  (rows.value.length ? rows.value : ['']).map((row) =>
    typeof row === 'string' ? { prompt: row, ...defaults.value } : row,
  ),
)
const issue = ref('')
const id = (i: number) => props.controlId + (i ? '-' + i : '')

function write(list: PromptList) {
  issue.value = ''
  if (!locked.value) setField(props.node, promptKey, list)
}
function update(i: number, changes: Partial<PromptRow>) {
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
    input.value = String(images.value[i][axis])
    issue.value = error + '，已保留原值。'
    return
  }
  update(i, { [axis]: value })
}
async function add() {
  const list = rows.value.slice()
  const previous = images.value.at(-1)!
  if (!list.length || !previous.prompt.trim()) {
    issue.value = '请先填写这一项的提示词。'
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
  write(list)
}
</script>
<template>
  <div class="prompt-list">
    <small v-if="upgrade" role="status">当前引擎不支持逐张设置尺寸。请更新引擎后编辑此列表。</small>
    <div v-for="(row, i) in images" :key="i" class="prompt-row">
      <div class="prompt-heading">
        <label :for="id(i)">提示词 {{ i + 1 }}</label>
        <button
          v-if="rows.length > 1"
          :aria-label="'上移提示词 ' + (i + 1)"
          :disabled="locked || !i"
          @click="move(i, i - 1)"
        >
          <ArrowUp :size="14" />
        </button>
        <button
          v-if="rows.length > 1"
          :aria-label="'下移提示词 ' + (i + 1)"
          :disabled="locked || i === rows.length - 1"
          @click="move(i, i + 1)"
        >
          <ArrowDown :size="14" />
        </button>
        <button
          :aria-label="'移除提示词 ' + (i + 1)"
          :disabled="locked || !rows.length"
          @click="write(rows.filter((_, n) => n !== i))"
        >
          <Trash2 :size="14" />
        </button>
      </div>
      <textarea
        :id="id(i)"
        :aria-label="'采样提示词 ' + (i + 1)"
        rows="3"
        :value="row.prompt"
        placeholder="输入画面描述，每项生成一张图"
        :disabled="locked"
        @change="update(i, { prompt: ($event.target as HTMLTextAreaElement).value })"
      />
      <div v-if="structured || upgrade" class="prompt-size">
        <label>
          宽
          <input
            type="number"
            :aria-label="'图片 ' + (i + 1) + ' 宽度'"
            :value="row.width"
            :min="fields['sample.width'].minimum ?? 64"
            :max="fields['sample.width'].maximum ?? 2048"
            :step="fields['sample.width'].multiple_of ?? 16"
            :disabled="locked"
            @change="changeSize(i, 'width', $event)"
          />
        </label>
        <button
          :aria-label="'交换图片 ' + (i + 1) + ' 宽高'"
          title="交换宽高"
          :disabled="locked || row.width === row.height"
          @click="update(i, { width: row.height, height: row.width })"
        >
          <ArrowLeftRight :size="14" />
        </button>
        <label>
          高
          <input
            type="number"
            :aria-label="'图片 ' + (i + 1) + ' 高度'"
            :value="row.height"
            :min="fields['sample.height'].minimum ?? 64"
            :max="fields['sample.height'].maximum ?? 2048"
            :step="fields['sample.height'].multiple_of ?? 16"
            :disabled="locked"
            @change="changeSize(i, 'height', $event)"
          />
        </label>
      </div>
      <small v-if="structured && typeof rows[i] === 'string'">沿用采样默认尺寸，修改宽高可单独指定。</small>
    </div>
    <p v-if="issue" role="alert" class="error">{{ issue }}</p>
    <button v-if="!locked" class="outline" @click="add">
      <Plus :size="14" />
      添加提示词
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
  border: 1px solid var(--line);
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
