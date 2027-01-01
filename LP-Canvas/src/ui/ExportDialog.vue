<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref } from 'vue'
import { exportText } from '../flow/editor'
import Modal from './Modal.vue'

const message = ref('')
const area = ref<HTMLTextAreaElement>()
async function copy() {
  if (!exportText.value) return
  try {
    await navigator.clipboard.writeText(exportText.value.content)
    message.value = tx('内容已复制')
  } catch {
    area.value?.select()
    message.value = tx('已全选，请手动复制')
  }
}
</script>
<template>
  <Modal v-if="exportText" :title="tx('导出到本地')" @close="exportText = undefined">
    <p>{{ tx('未能写入文件。可以复制下方内容，保存为 {0}。', exportText.filename) }}</p>
    <textarea ref="area" :aria-label="tx('待导出内容')" readonly :value="exportText.content" rows="12" />
    <template #footer>
      <span role="status">{{ message }}</span>
      <button class="primary" @click="copy">{{ tx('复制内容') }}</button>
    </template>
  </Modal>
</template>
<style scoped>
textarea {
  width: 100%;
  font-family: var(--mono);
}
</style>
