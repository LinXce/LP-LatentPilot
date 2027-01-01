<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { closingPage, saveForm, saveWorkflow } from '../library/workflowSave'
import { closePage } from '../flow/editor'
import { available } from '../library/state'
import EntryForm from '../library/EntryForm.vue'
import Modal from './Modal.vue'
function discard() {
  if (closingPage.value) closePage(closingPage.value)
  closingPage.value = undefined
}
</script>
<template>
  <EntryForm
    v-if="saveForm"
    :initial="saveForm"
    @close="saveForm = undefined"
    @saved="saveForm = undefined"
  />
  <Modal
    v-else-if="closingPage"
    :title="tx('保存工作流修改？')"
    class="close-page-dialog"
    focus-close
    @close="closingPage = undefined"
  >
    <p>{{ tx('「{0}」有未保存的修改。选择「不保存」将丢失这些修改。', closingPage.flow.name) }}</p>
    <p v-if="!available" class="warning">
      {{ tx('工作流库未连接。请点右上角 × 返回，重新连接或先导出文件。') }}
    </p>
    <template #footer>
      <button class="outline discard" @click="discard">{{ tx('不保存') }}</button>
      <button class="primary" :disabled="!available" @click="saveWorkflow(false, closingPage, true)">
        {{ tx('保存并关闭') }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.close-page-dialog {
  max-width: 470px;
  overflow-wrap: anywhere;
}
.close-page-dialog p {
  margin: 0.4em 0;
}
.close-page-dialog :deep(footer) {
  align-items: stretch;
}
.discard {
  color: var(--error);
  border-color: currentColor;
}
.discard:hover {
  background: color-mix(in srgb, var(--error) 9%, transparent);
}
</style>
