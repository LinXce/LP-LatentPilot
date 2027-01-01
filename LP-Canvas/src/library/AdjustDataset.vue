<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, defineAsyncComponent, shallowRef, ref } from 'vue'
import { Crop } from '@lucide/vue'
import { snapshot } from '../client'
import { branchIndex } from '../flow/branches'
import { doc } from '../flow/editor'
import { effective } from '../flow/modules'
import { catalogFor } from '../flow/fields'
import { editsOf, validEdits, type DatasetEdit } from '../flow/datasetEdits'
import type { Block, Params } from '../flow/types'
import Modal from '../ui/Modal.vue'

const props = defineProps<{ params: Params; node?: Block; disabled?: boolean }>()
const emit = defineEmits<{ change: [edits: DatasetEdit[]] }>()
const DatasetGallery = defineAsyncComponent(() => import('./DatasetGallery.vue'))
const draft = shallowRef<DatasetEdit[]>()
const error = ref('')
const source = computed(() =>
  props.node ? effective(doc.value, props.node, snapshot.value.capabilities.nodes) : props.params,
)
const current = computed(() => editsOf(source.value))
const defaults = computed(() => {
  if (!props.node) return
  const index = branchIndex(doc.value)
  const target = index.outgoing.get(props.node.id)?.find((e) => e.port === 'subset')?.target
  const group = target ? index.byId.get(target) : undefined
  return {
    ...(group && effective(doc.value, group, snapshot.value.capabilities.nodes)),
    model: catalogFor(props.node).base_model,
  }
})
function update(list: DatasetEdit[]) {
  if (!validEdits(list)) {
    error.value = tx('请检查图片名和规则，最多 128 条标签操作和 10000 项调整')
    return
  }
  error.value = ''
  draft.value = list
}
function save() {
  if (!draft.value || !validEdits(draft.value) || props.disabled) return
  emit('change', draft.value)
  draft.value = undefined
}
</script>
<template>
  <button
    v-if="snapshot.capabilities.features.includes('dataset_edits')"
    type="button"
    class="outline adjust-open"
    :disabled="disabled || !source['data.directory']"
    @click="update(current)"
  >
    <Crop :size="15" />
    {{ tx('裁切、排除和标签调整') }}
    <span v-if="current.length">{{ tx('· {0} 项', current.length) }}</span>
  </button>
  <Teleport v-if="draft" to="body">
    <Modal
      :title="tx('数据集调整')"
      class="dataset-preview-window adjustment-window"
      @close="draft = undefined"
    >
      <DatasetGallery :params="source" :draft="draft" :defaults="defaults" @change="update" />
      <template #footer>
        <span v-if="error" class="error" role="alert">{{ error }}</span>
        <span v-else class="adjust-tip">
          {{ tx('仅保存调整规则，原图与标签文件不变。共 {0} 项。', draft.length) }}
        </span>
        <button type="button" class="outline" :disabled="!draft.length" @click="update([])">
          {{ tx('清空调整') }}
        </button>
        <button type="button" class="primary" :disabled="disabled" @click="save">
          {{ tx('应用到{0}', node ? tx('节点') : tx('草稿')) }}
        </button>
      </template>
    </Modal>
  </Teleport>
</template>
<style scoped>
.adjust-open {
  width: 100%;
  font-size: 13px;
  min-height: 34px;
  padding: 6px;
  white-space: normal;
}
.adjust-tip {
  margin-right: auto;
  color: var(--muted);
  font-size: 12px;
}
</style>
