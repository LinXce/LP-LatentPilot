<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { ref } from 'vue'
import { FolderOpen } from '@lucide/vue'
import Modal from './Modal.vue'
import PathPicker from './PathPicker.vue'
import { api } from '../http'
import { optionalSizeFields, sizeUpgrade } from '../flow/size'
import { openPage } from '../flow/editor'
import { layout } from '../flow/visual'
import { readWorkflow } from '../flow/graph'
import { opened } from '../library/state'
import { importDialog } from '../flow/preflight'
const text = ref(''),
  base = ref(''),
  err = ref(''),
  busy = ref(false),
  chooser = ref<HTMLInputElement>()
async function selectFile(e: Event) {
  const input = e.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  try {
    if (file.size > 512000) throw Error(tx('文件超过 512 KB'))
    text.value = await file.text()
    err.value = ''
  } catch (error) {
    err.value = String(error)
  } finally {
    input.value = ''
  }
}
async function apply() {
  busy.value = true
  err.value = ''
  try {
    const data = await api('/workflows/import', { native: text.value, base: base.value })
    if (importDialog.value) {
      const flow = readWorkflow(JSON.stringify(data))
      openPage({ ...flow, nodes: layout(flow) })
      opened.value = undefined
      importDialog.value = false
    }
  } catch (e) {
    const message = errorMessage(e)
    const field = optionalSizeFields.find((key) => message.includes(tx('不支持的配置项 {0}', key)))
    err.value = field ? sizeUpgrade(field) : message
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <Modal :title="tx('导入原生配置')" @close="importDialog = false">
    <div class="flex-row">
      <input type="file" ref="chooser" hidden accept=".toml" @change="selectFile" />
      <button class="outline" @click="chooser?.click()">
        <FolderOpen :size="16" />
        {{ tx('打开 TOML') }}
      </button>
      <span class="dialog-hint">{{ tx('读取配置后可编辑，原文件保持不变。') }}</span>
    </div>
    <p>{{ tx('相对路径需要先选择配置所在目录，绝对路径可跳过这一步。') }}</p>
    <PathPicker field="imports" :value="base" @change="base = String($event || '')" />
    <p>
      {{ tx('配置中的模型、数据、缓存和输出位置需要分别授权。输出使用 output.parent，每次分配独立目录。') }}
    </p>
    <textarea
      class="code"
      v-model="text"
      rows="11"
      :aria-label="tx('原生配置')"
      :placeholder="tx('粘贴 LP-Trainer TOML')"
      spellcheck="false"
    />
    <p class="error" v-if="err">{{ err }}</p>
    <template #footer>
      <button @click="importDialog = false">{{ tx('取消') }}</button>
      <button class="primary" :disabled="!text.trim() || busy" @click="apply">
        {{ tx('转为工作流') }}
      </button>
    </template>
  </Modal>
</template>
