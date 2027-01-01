<script setup lang="ts">
import { computed, ref, shallowRef } from 'vue'
import Modal from '../ui/Modal.vue'
import PresetForm from './PresetForm.vue'
import Inventory from './Inventory.vue'
import { api } from '../client'
import { readWorkflow } from '../flow/graph'
import type { Params, Workflow } from '../flow/types'
import { type Draft, type Summary, available, message, titles } from './state'
const props = defineProps<{ initial: Draft }>()
const emit = defineEmits<{ close: []; saved: [row: Summary] }>()
const { kind, id, revision, updating } = props.initial
const name = ref(props.initial.name),
  value = shallowRef(props.initial.payload)
const busy = ref(false),
  error = ref(''),
  discard = ref(false)
const changed = computed(() => name.value !== props.initial.name || value.value !== props.initial.payload)
const title = computed(
  () => (updating ? '更新' : id ? '编辑' : kind === 'workflow' ? '保存' : '新建') + titles[kind],
)
const data = computed(() => {
  const params = { ...value.value } as Params
  if (kind === 'dataset') {
    if (params['data.caption_format'] !== 'fixed') delete params['data.fixed_caption']
    if (params['data.caption_format'] === 'layout_json') {
      delete params['data.prefix']
      delete params['data.suffix']
      delete params['data.flip']
    }
  }
  return params
})
const graph = computed(() => value.value as Workflow)
function cancel() {
  if (busy.value) return
  if (changed.value) discard.value = true
  else emit('close')
}
async function save() {
  if (busy.value || !available.value || !name.value.trim()) return
  error.value = ''
  busy.value = true
  try {
    const payload =
      kind === 'workflow'
        ? readWorkflow(JSON.stringify({ ...graph.value, name: name.value.trim() }))
        : data.value
    const row = await api<Summary>('/library/save', { kind, name: name.value, payload, id, revision })
    emit('saved', row)
  } catch (e) {
    error.value = message(e)
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <Modal :title="title" class="entry-form" @close="cancel">
    <fieldset :disabled="busy">
      <label class="entry-field">
        名称
        <input
          v-model="name"
          autofocus
          maxlength="120"
          :placeholder="titles[kind] + '名称'"
          @keydown.enter.prevent="!$event.isComposing && save()"
        />
      </label>
      <template v-if="kind === 'workflow'">
        <p>
          {{ graph.nodes.length }} 个节点，{{ graph.edges.length }}
          条连接。保存在当前引擎的本机资源库中，包含节点草稿和视图。
        </p>
        <p class="overwrite" v-if="updating">
          确认保存后，将用当前画布覆盖库中「{{ initial.name }}」的内容。已提交的训练与历史快照保持原样。
        </p>
      </template>
      <template v-else>
        <PresetForm :kind="kind" :params="value as Params" @change="value = $event" />
        <Inventory :kind="kind" :payload="data" />
      </template>
    </fieldset>
    <template #footer>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <p v-else-if="!available" class="error" role="alert">资源库暂时不可用。请恢复连接后再保存。</p>
      <button :disabled="busy" @click="cancel">取消</button>
      <button class="primary" :disabled="busy || !available || !name.trim()" @click="save">
        {{ busy ? '正在保存…' : updating ? '确认更新' : '保存' }}
      </button>
    </template>
    <Modal v-if="discard" title="放弃未保存的更改？" @close="discard = false">
      <p>本次编辑尚未保存。放弃后保留原有条目。</p>
      <template #footer>
        <button class="outline" @click="discard = false">继续编辑</button>
        <button class="danger" @click="emit('close')">放弃更改</button>
      </template>
    </Modal>
  </Modal>
</template>
<style>
.modal.entry-form {
  width: min(94vw, 610px);
}
.entry-form fieldset {
  border: 0;
  min-width: 0;
  padding: 0;
  margin: 0;
}
.entry-form .entry-field {
  display: grid;
  gap: 6px;
  min-width: 0;
  margin-bottom: 14px;
  font-size: 13px;
}
.entry-form .entry-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0 14px;
}
.entry-form .entry-field textarea {
  resize: vertical;
}
.entry-form .entry-field :is(input, select, textarea) {
  width: 100%;
}
.entry-form .switches {
  gap: 10px 14px;
  font-size: 13px;
  margin: 4px 0 15px;
}
.entry-form .switches label {
  display: flex;
  align-items: center;
  gap: 5px;
}
.entry-form .switches input {
  accent-color: var(--a);
}
.entry-form .overwrite {
  color: var(--warn);
  overflow-wrap: anywhere;
}
.entry-form .inventory {
  margin: 10px 0;
}
.entry-form > footer {
  flex-wrap: wrap;
}
.entry-form > footer p.error {
  width: 100%;
  margin: 0;
  color: var(--error);
  overflow-wrap: anywhere;
  max-height: 18dvh;
  overflow: auto;
}
@media (max-width: 430px) {
  .modal.entry-form > .modal-content {
    padding: 12px;
  }
  .entry-form .entry-grid:not(.switches) {
    grid-template-columns: 1fr;
  }
}
</style>
