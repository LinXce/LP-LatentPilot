<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, nextTick, ref } from 'vue'
import { Plus, ListPlus, Trash2, ArrowLeftRight, Check } from '@lucide/vue'
import { api, snapshot } from '../client'
import { errorMessage } from '../format'
import Modal from '../ui/Modal.vue'
import {
  fallbackSize,
  promptProblem,
  splitLines,
  templateBody,
  type PromptEdit,
  type PromptSet,
} from './templates'

const props = defineProps<{ initial?: PromptSet; edit?: PromptEdit }>()
const emit = defineEmits<{ close: []; saved: [id: string, name: string] }>()
const name = ref(props.edit?.name ?? '')
const negative = ref(props.initial?.negative ?? '')
const blankRow = () => ({ prompt: '', ...fallbackSize })
const rows = ref(props.initial?.rows.length ? props.initial.rows.map((row) => ({ ...row })) : [blankRow()])
const fields = computed(() => Object.values(snapshot.value.catalogs)[0]?.fields ?? {})
const error = ref('')
const busy = ref(false)
const bulk = ref(false)
const lines = ref('')
const size = computed(() => rows.value.at(-1) ?? fallbackSize)
const parsed = computed(() => splitLines(lines.value, size.value))
const inputs = ref<HTMLTextAreaElement[]>([])
const list = computed(() => (rows.value.length === 1 && !rows.value[0].prompt.trim() ? [] : rows.value))
const draft = computed(() => ({ rows: list.value, negative: negative.value.trim() || undefined }))
const signature = () => JSON.stringify([name.value, rows.value, negative.value, lines.value])
const original = signature()
const discard = ref(false)
function close() {
  if (busy.value) return
  if (original === signature()) emit('close')
  else discard.value = true
}
async function add() {
  const { width, height } = size.value
  rows.value.push({ prompt: '', width, height })
  await nextTick()
  inputs.value.at(-1)?.focus()
}
function changed() {
  discard.value = false
  error.value = ''
}
function clearBatch() {
  lines.value = ''
  bulk.value = false
  changed()
}
function paste() {
  if (!parsed.value.length) return
  rows.value = [...list.value, ...parsed.value]
  clearBatch()
}
async function save() {
  if (busy.value) return
  discard.value = false
  const title = name.value.trim()
  error.value = !title
    ? tx('请填写模板名称')
    : lines.value.trim()
      ? tx('请先确认按行添加或清空待添加的文本')
      : (promptProblem(draft.value, fields.value) ?? '')
  if (error.value) return
  busy.value = true
  try {
    const saved = await api<{ id: string }>('/library/save', templateBody(title, draft.value, props.edit))
    emit('saved', saved.id, title)
  } catch (e) {
    error.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <Modal
    :title="edit ? tx('编辑提示词模板') : initial ? tx('存为提示词模板') : tx('新建提示词模板')"
    class="prompt-template-form"
    :close-locked="busy"
    @close="close"
  >
    <fieldset :disabled="busy" @input="changed">
      <label>
        {{ tx('模板名称') }}
        <input
          v-model="name"
          maxlength="120"
          autofocus
          :placeholder="tx('例如 人像 · 自然光')"
          :aria-label="tx('模板名称')"
        />
      </label>
      <div class="flex-row actions">
        <strong>{{ tx('正向提示词') }}</strong>
        <span class="grow" />
        <button class="outline" :aria-expanded="bulk" @click="bulk = !bulk">
          <ListPlus :size="14" />
          {{ tx('按行添加') }}
        </button>
        <button class="outline" @click="add">
          <Plus :size="14" />
          {{ tx('新增一条') }}
        </button>
      </div>
      <section v-if="bulk" class="batch">
        <textarea
          v-model="lines"
          rows="4"
          :placeholder="tx('每行一条，忽略空行')"
          :aria-label="tx('批量提示词')"
        />
        <div class="flex-row">
          <small>{{ tx('每条 {0} × {1}，添加后可调整', size.width, size.height) }}</small>
          <span class="grow" />
          <button class="outline" @click="clearBatch">{{ tx('清空并收起') }}</button>
          <button class="primary" :disabled="!parsed.length" @click="paste">
            {{ tx('添加 {0} 条', parsed.length) }}
          </button>
        </div>
      </section>
      <section v-for="(row, i) in rows" :key="i" class="entry">
        <div class="flex-row dimensions">
          <strong>{{ tx('第 {0} 条', i + 1) }}</strong>
          <span class="grow" />
          <label>
            {{ tx('宽') }}
            <input
              type="number"
              :aria-label="tx('第 {0} 条宽度', i + 1)"
              v-model.number="row.width"
              min="64"
              max="2048"
              step="16"
            />
          </label>
          <button
            :title="tx('交换宽高')"
            :aria-label="tx('交换第 {0} 条宽高', i + 1)"
            @click="[row.width, row.height] = [row.height, row.width]"
          >
            <ArrowLeftRight :size="14" />
          </button>
          <label>
            {{ tx('高') }}
            <input
              type="number"
              :aria-label="tx('第 {0} 条高度', i + 1)"
              v-model.number="row.height"
              min="64"
              max="2048"
              step="16"
            />
          </label>
          <button
            :title="tx('删除此条')"
            :aria-label="tx('删除第 {0} 条', i + 1)"
            @click="rows.splice(i, 1)"
          >
            <Trash2 :size="15" />
          </button>
        </div>
        <textarea
          ref="inputs"
          v-model="row.prompt"
          :aria-label="tx('模板正向提示词 {0}', i + 1)"
          rows="3"
          :placeholder="tx('描述一张图，换行仍属于同一张图')"
        />
      </section>
      <label>
        {{ tx('共用负向提示词') }}
        <textarea
          v-model="negative"
          rows="2"
          :aria-label="tx('模板负向提示词')"
          :placeholder="tx('可选，也可以只保存负向提示词')"
        />
      </label>
    </fieldset>
    <template #footer>
      <template v-if="discard">
        <strong>{{ tx('放弃未保存的修改？') }}</strong>
        <span class="grow" />
        <button class="outline" @click="discard = false">{{ tx('继续编辑') }}</button>
        <button class="outline error" @click="emit('close')">{{ tx('放弃修改') }}</button>
      </template>
      <template v-else>
        <span v-if="error" role="alert" class="error">{{ error }}</span>
        <span class="grow" />
        <button :disabled="busy" @click="close">{{ tx('取消') }}</button>
        <button class="primary" :disabled="busy" @click="save">
          <Check :size="15" />
          {{ tx('保存模板') }}
        </button>
      </template>
    </template>
  </Modal>
</template>
<style scoped>
fieldset {
  padding: 0;
  border: 0;
  margin: 0;
  min-width: 0;
  display: grid;
  gap: 14px;
}
label {
  display: grid;
  gap: 6px;
  font-weight: 500;
}
textarea {
  display: block;
  resize: vertical;
  line-height: 1.55;
  font-weight: 400;
}
.entry,
.batch {
  display: grid;
  gap: 9px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 10px;
}
.batch {
  background: var(--tint-bg);
  border-color: var(--accent-line);
}
.flex-row {
  flex-wrap: wrap;
}
.dimensions {
  font-size: 13px;
  color: var(--sub);
  gap: 6px;
}
.dimensions label {
  display: flex;
  align-items: center;
  gap: 5px;
}
.dimensions label input[type='number'] {
  width: 78px;
  padding: 5px 7px;
}
.dimensions button {
  padding: 5px;
  color: var(--a);
}
.actions button {
  font-size: 13px;
  padding: 6px 10px;
}
small {
  color: var(--sub);
}
[role='alert'] {
  flex: 1 1 220px;
  overflow-wrap: anywhere;
  font-size: 13px;
}
</style>
