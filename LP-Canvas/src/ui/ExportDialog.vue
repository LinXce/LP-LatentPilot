<script setup lang="ts">
import { ref } from 'vue'
import { exportText } from '../flow/editor'
import Modal from './Modal.vue'

const message = ref('')
const area = ref<HTMLTextAreaElement>()
async function copy() {
  if (!exportText.value) return
  try {
    await navigator.clipboard.writeText(exportText.value.content)
    message.value = '内容已复制'
  } catch {
    area.value?.select()
    message.value = '已全选，请手动复制'
  }
}
</script>
<template>
  <Modal v-if="exportText" title="导出到本地" @close="exportText = undefined">
    <p>未能写入文件。可以复制下方内容，保存为 {{ exportText.filename }}。</p>
    <textarea ref="area" aria-label="待导出内容" readonly :value="exportText.content" rows="12" />
    <template #footer>
      <span role="status">{{ message }}</span>
      <button class="primary" @click="copy">复制内容</button>
    </template>
  </Modal>
</template>
<style scoped>
textarea {
  width: 100%;
  font-family: var(--mono);
}
</style>
