<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { onScopeDispose, ref } from 'vue'
import { FileInput, UploadCloud } from '@lucide/vue'
import { online, snapshot } from '../client'
import { importLocal } from '../flow/workflowTransfer'
import { doc, readonly, openPage } from '../flow/editor'
import { importDialog } from '../flow/preflight'
import { message, opened, pageBusy } from '../library/state'
import { startOpen } from './setup'
import KeyHint from './KeyHint.vue'

const picker = ref<HTMLInputElement>()
const dragging = ref(false)
const error = ref('')
const busy = ref(false)
let active = true
onScopeDispose(() => {
  active = false
})
async function load(files?: FileList | null) {
  dragging.value = false
  if (!files?.length || busy.value) return
  if (files.length !== 1 || !files[0].name.toLowerCase().endsWith('.json')) {
    error.value = tx('请一次选择一个 .lpflow.json 或 .json 工作流文件。')
    return
  }
  const before = doc.value
  busy.value = true
  error.value = ''
  try {
    const next = await importLocal(files[0])
    if (!active || readonly.value || pageBusy.value) return
    if (before !== doc.value) throw Error(tx('当前画布已更改，请重新选择工作流文件'))
    openPage(next)
    opened.value = undefined
    startOpen.value = undefined
  } catch (e) {
    error.value = message(e)
  } finally {
    busy.value = false
    if (picker.value) picker.value.value = ''
  }
}
function native() {
  startOpen.value = undefined
  importDialog.value = true
}
</script>
<template>
  <div class="import-workflow" :aria-busy="busy">
    <input ref="picker" type="file" hidden accept=".json" @change="load(picker?.files)" />
    <button
      class="file-drop"
      :class="{ dragging }"
      :disabled="busy"
      @dragover.prevent="dragging = true"
      @dragleave="dragging = false"
      @drop.stop.prevent="load($event.dataTransfer?.files)"
      @click="picker?.click()"
    >
      <UploadCloud :size="36" :stroke-width="1.6" />
      <strong>{{ busy ? tx('正在读取工作流…') : tx('选择工作流文件') }}</strong>
      <span>{{ tx('也可拖入 .lpflow.json 或 .json 文件，最大 2 MiB') }}</span>
    </button>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p>
      {{
        tx('在新页签中打开。跨设备文件会匹配资源库中的同名模型和数据集，缺少的路径可在「训练准备」补齐。按')
      }}
      <KeyHint keys="Ctrl + S" />
      {{ tx('保存到本地工作流，原文件保持不变。') }}
    </p>
    <div class="native">
      <div>
        <strong>{{ tx('LP-Trainer 原生配置') }}</strong>
        <p>
          {{
            online && snapshot.capabilities.features.includes('native')
              ? tx('选择 TOML 文件或粘贴配置，转换成工作流。')
              : tx('连接支持原生配置的本机引擎后可导入 TOML。')
          }}
        </p>
      </div>
      <button
        class="outline"
        :disabled="busy || !online || !snapshot.capabilities.features.includes('native')"
        @click="native"
      >
        <FileInput :size="16" />
        {{ tx('导入原生配置') }}
      </button>
    </div>
  </div>
</template>
<style scoped>
.import-workflow {
  display: grid;
  gap: 14px;
  padding: 8px 0;
}
.file-drop {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-height: clamp(160px, 29dvh, 252px);
  padding: 14px;
  text-align: center;
  border: 1px dashed var(--border);
  color: var(--a);
  background: var(--panel);
  white-space: normal;
}
.file-drop > * {
  pointer-events: none;
}
.file-drop strong {
  font-size: 16px;
}
.file-drop span,
p {
  font-size: 13px;
  line-height: 1.6;
  color: var(--muted);
  margin: 0;
}
.file-drop.dragging,
.file-drop:hover:not(:disabled) {
  background: var(--raised);
  border-color: var(--a);
}
.native {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  border-top: 1px solid var(--line);
  padding-top: 20px;
  margin-top: 8px;
}
.native p {
  margin-top: 5px;
}
.error {
  color: var(--error);
  overflow-wrap: anywhere;
}
</style>
