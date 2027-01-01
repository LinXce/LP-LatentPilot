<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { defineAsyncComponent, ref } from 'vue'
import { Images } from '@lucide/vue'
import type { Params } from '../flow/types'
import Modal from '../ui/Modal.vue'
import { canPreviewDataset } from './state'

defineProps<{ params: Params; iconOnly?: boolean }>()
const DatasetGallery = defineAsyncComponent(() => import('./DatasetGallery.vue'))
const expanded = ref(false)
</script>

<template>
  <button
    v-if="canPreviewDataset && (!iconOnly || params['data.directory'])"
    type="button"
    class="dataset-preview-button"
    :class="{ outline: !iconOnly }"
    :aria-label="iconOnly ? tx('预览数据集图片') : undefined"
    aria-haspopup="dialog"
    :disabled="!params['data.directory']"
    :title="params['data.directory'] ? tx('浏览目录中的图片和文本标签') : tx('请先选择数据目录')"
    @click="expanded = true"
  >
    <Images :size="15" />
    <template v-if="!iconOnly">{{ tx('预览图片') }}</template>
  </button>
  <Teleport to="body" v-if="expanded && canPreviewDataset && params['data.directory']">
    <Modal class="dataset-preview-window" :title="tx('数据集图片预览')" @close="expanded = false">
      <DatasetGallery :params="params" />
    </Modal>
  </Teleport>
</template>
<style scoped>
.inspector .dataset-preview-button {
  margin-bottom: 8px;
  width: 100%;
  font-size: 13px;
}
</style>
