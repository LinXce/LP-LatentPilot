<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onMounted, ref, shallowRef, watch } from 'vue'
import Modal from '../ui/Modal.vue'
import CollectionEditor from './CollectionEditor.vue'
import PairEditor from './PairEditor.vue'
import DatasetVersions from './DatasetVersions.vue'
import { resolved } from '../flow/resources'
import { CollectionError, collectionOf, representative, validateCollection } from './collections'
import { api, snapshot } from '../client'
import { readWorkflow } from '../flow/graph'
import type { Params, Workflow } from '../flow/types'
import { type Draft, type Summary, available, message, titles, supportsSets } from './state'
const props = defineProps<{ initial: Draft }>()
const emit = defineEmits<{ close: []; saved: [row: Summary] }>()
const { kind, id, revision, updating } = props.initial
const name = ref(props.initial.name)
const original =
  props.initial.collection ??
  collectionOf(
    kind === 'model' ? 'model' : 'dataset',
    kind === 'workflow' ? {} : (props.initial.payload as Params),
  )
const group = shallowRef(original)
const restored = ref(0)
function loadVersion(value: typeof original) {
  group.value = value
  restored.value++
}
const suggestion = computed(() => {
  if (kind === 'workflow' || id || props.initial.name) return ''
  const path = representative(group.value.entries[group.value.primary].params)
  if (!path) return ''
  const leaf = resolved(path).split(/[/\\]/).filter(Boolean).at(-1) ?? ''
  return Array.from(leaf.trim()).slice(0, 120).join('')
})
const customName = ref(false)
watch(suggestion, (next) => {
  if (!customName.value) name.value = next
})
const saveName = computed(() => name.value.trim() || suggestion.value)
const editor = ref<InstanceType<typeof CollectionEditor>>()
const startAtDirectory =
  kind === 'dataset' &&
  !id &&
  !props.initial.name &&
  !representative(original.entries[original.primary].params)
onMounted(() => {
  if (startAtDirectory) void editor.value?.reveal({ index: original.primary, field: 'data.directory' })
})
const multiple = kind !== 'workflow' && supportsSets.value
const busy = ref(false),
  error = ref(''),
  discard = ref(false)
watch([name, group], () => {
  error.value = ''
})
const changed = computed(() => name.value !== props.initial.name || group.value !== original)
const title = computed(() =>
  props.initial.saveAs
    ? tx('另存为工作流')
    : (updating ? tx('更新') : id ? tx('编辑') : kind === 'workflow' ? tx('保存') : tx('新建')) +
      (group.value.paired ? tx('配对图片') : titles[kind]),
)
const graph = computed(() => props.initial.payload as Workflow)
function content() {
  if (kind === 'workflow')
    return { payload: readWorkflow(JSON.stringify({ ...graph.value, name: name.value.trim() })) }
  const collection = validateCollection(kind, group.value, Object.values(snapshot.value.catalogs)[0].fields)
  if (multiple) {
    if (!supportsSets.value) throw Error(tx('当前服务已改变，请确认版本后重试'))
    return { collection }
  }
  if (props.initial.collection || collection.entries.length !== 1)
    throw Error(tx('此条目需要支持多路径的本机服务'))
  return { payload: collection.entries[0].params }
}
function cancel() {
  if (busy.value) return
  if (changed.value) discard.value = true
  else emit('close')
}
async function save() {
  if (busy.value || !available.value || !saveName.value) return
  error.value = ''
  busy.value = true
  try {
    const row = await api<Summary>('/library/save', {
      kind,
      name: saveName.value,
      id,
      revision,
      ...content(),
    })
    props.initial.onStored?.(row)
    emit('saved', row)
  } catch (e) {
    error.value = message(e)
    if (e instanceof CollectionError) void editor.value?.reveal(e)
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <Modal
    :title="title"
    class="entry-form"
    :class="{ 'group-window': multiple }"
    :data-unsaved="changed || busy || undefined"
    @close="cancel"
  >
    <fieldset :disabled="busy">
      <p v-if="initial.notice" role="alert" class="warning">{{ initial.notice }}</p>
      <div class="entry-field">
        <span>
          {{ tx('名称') }}
          <small v-if="suggestion && !customName" class="required-note">{{ tx('自动') }}</small>
        </span>
        <input
          :aria-label="tx('名称')"
          v-model="name"
          @input="customName = !!($event.target as HTMLInputElement).value.trim()"
          :autofocus="!startAtDirectory"
          maxlength="120"
          :placeholder="
            suggestion ||
            (kind === 'workflow' || id || initial.name
              ? tx('{0}名称', titles[kind])
              : tx('选好路径后自动命名，也可以自行填写'))
          "
          @keydown.enter.prevent="!$event.isComposing && save()"
        />
      </div>
      <DatasetVersions
        v-if="
          kind === 'dataset' &&
          id &&
          revision &&
          snapshot.capabilities.features.includes('dataset_versions')
        "
        :id="id"
        :revision="revision"
        :changed="changed"
        @restore="loadVersion"
      />
      <template v-if="kind === 'workflow'">
        <p>
          {{
            tx(
              '{0} 个节点，{1} 条连接。{2}，包含节点草稿和视图。',
              graph.nodes.length,
              graph.edges.length,
              snapshot.capabilities.features.includes('workflow_files')
                ? tx('保存为本机 .lpflow.json 文件')
                : tx('保存到本机工作流库'),
            )
          }}
        </p>
        <p class="overwrite" v-if="updating">
          {{
            tx(
              '确认保存后，将用当前画布覆盖库中「{0}」的内容。已提交的训练与历史快照保持原样。',
              initial.name,
            )
          }}
        </p>
      </template>
      <PairEditor v-else-if="group.paired" v-model="group" />
      <CollectionEditor
        :key="restored"
        ref="editor"
        v-else
        :kind="kind"
        :multiple="multiple"
        v-model="group"
        :active="initial.active"
      />
    </fieldset>
    <template #footer>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <p v-else-if="!available" class="error" role="alert">
        {{ tx('资源库暂时不可用。请恢复连接后再保存。') }}
      </p>
      <button :disabled="busy" @click="cancel">{{ tx('取消') }}</button>
      <button class="primary" :disabled="busy || !available || !saveName" @click="save">
        {{ busy ? tx('正在保存…') : updating ? tx('确认更新') : tx('保存') }}
      </button>
    </template>
    <Modal v-if="discard" :title="tx('放弃未保存的更改？')" @close="discard = false">
      <p>{{ tx('本次编辑尚未保存。放弃后保留原有条目。') }}</p>
      <template #footer>
        <button class="outline" @click="discard = false">{{ tx('继续编辑') }}</button>
        <button class="danger" @click="emit('close')">{{ tx('放弃更改') }}</button>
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
  gap: 0 16px;
}
.entry-form .entry-field textarea {
  resize: vertical;
}
.entry-form .entry-field :is(input, select, textarea) {
  width: 100%;
}
.entry-form .directory-heading {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 16px;
}
.entry-form .directory-heading label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  cursor: pointer;
}
.entry-form .directory-heading input[type='checkbox'] {
  width: auto;
  margin: 0;
  accent-color: var(--a);
}
.entry-form .dataset-note {
  font-size: 12px;
  line-height: 1.6;
  color: var(--sub);
  margin: 8px 0;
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
  .modal.entry-form:not(.group-window) > .modal-content {
    padding: 12px;
  }
  .entry-form .entry-grid {
    grid-template-columns: 1fr;
  }
}
</style>
