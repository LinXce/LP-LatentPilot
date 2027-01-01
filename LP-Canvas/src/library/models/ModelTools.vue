<script setup lang="ts">
import { defineAsyncComponent } from 'vue'
import { ArrowLeft } from '@lucide/vue'
import { tx } from '../../i18n/core.ts'
import type { Item } from '../state'
import type { ModelTool, ScannedModel } from './access'

defineProps<{ tool: ModelTool; busy: boolean; row?: Item; index: number }>()
const emit = defineEmits<{
  close: []
  busy: [value: boolean]
  done: [message: string, key?: string]
  edit: [item: ScannedModel]
  download: [item: ScannedModel]
  follow: [job: string]
  followPacking: [job: string]
}>()
function done(message: string, key?: string) {
  emit('done', message, key)
}

const ModelScan = defineAsyncComponent(() => import('./ModelScan.vue'))
const ModelRepair = defineAsyncComponent(() => import('./ModelRepair.vue'))
const ModelDownload = defineAsyncComponent(() => import('./ModelDownload.vue'))
const ModelQuantize = defineAsyncComponent(() => import('./ModelQuantize.vue'))
</script>
<template>
  <div class="model-tool-title">
    <button class="outline" :disabled="busy" @click="$emit('close')">
      <ArrowLeft :size="16" />
      {{ tx('返回模型库') }}
    </button>
    <h2>
      {{
        {
          comfy: tx('导入 ComfyUI 模型'),
          scan: tx('扫描本地模型'),
          repair: tx('修复模型路径'),
          download: tx('下载模型'),
          quantize: tx('创建量化副本'),
        }[tool.id]
      }}
    </h2>
  </div>
  <ModelScan
    v-if="tool.id === 'comfy' || tool.id === 'scan'"
    :comfy="tool.id === 'comfy'"
    @busy="$emit('busy', $event)"
    @done="done"
    @edit="$emit('edit', $event)"
    @download="$emit('download', $event)"
  />
  <ModelRepair v-else-if="tool.id === 'repair'" @busy="$emit('busy', $event)" @done="done" />
  <ModelQuantize
    v-else-if="tool.id === 'quantize'"
    :item="row"
    :index="index"
    :show-progress="tool.progress"
    @busy="$emit('busy', $event)"
    @follow="$emit('followPacking', $event)"
    @done="done"
  />
  <ModelDownload
    v-else-if="tool.id === 'download'"
    :initial="tool.initial"
    @follow="$emit('follow', $event)"
    @busy="$emit('busy', $event)"
    @done="done"
  />
</template>
