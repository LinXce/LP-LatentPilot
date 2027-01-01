<script setup lang="ts">
import { ref, shallowRef, watch, onScopeDispose } from 'vue'
import { ScanSearch } from '@lucide/vue'
import { api } from '../client'
import { available, message } from './state'
import type { PresetKind } from './bindings'
import type { Params } from '../flow/types'
const props = defineProps<{ kind: PresetKind; payload: Params }>()
type Report = {
  missing?: string[]
  parts?: Record<string, number>
  images?: number
  caption_format?: string
}
const report = shallowRef<Report>()
const error = ref(''),
  busy = ref(false)
let task: AbortController | undefined
function reset() {
  task?.abort()
  task = undefined
  busy.value = false
  report.value = undefined
  error.value = ''
}
onScopeDispose(reset)
watch(() => props.payload, reset)
async function check() {
  reset()
  const current = (task = new AbortController())
  busy.value = true
  try {
    const result = await api<Report>(
      '/library/inspect',
      { kind: props.kind, payload: props.payload },
      true,
      AbortSignal.any([current.signal, AbortSignal.timeout(180000)]),
    )
    if (current === task) report.value = result
  } catch (e) {
    if (current === task) error.value = message(e)
  } finally {
    if (current === task) busy.value = false
  }
}
</script>
<template>
  <div class="inventory">
    <button class="outline" :disabled="busy || !available" @click="check">
      <ScanSearch :size="15" />
      {{ busy ? '正在检查…' : kind === 'model' ? '检查本地分件' : '检查图片与字幕' }}
    </button>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <div v-else-if="report" role="status">
      <template v-if="report.images !== undefined">
        {{ report.images }} 张图片 ·
        {{ report.caption_format === 'fixed' ? '使用固定提示词' : '字幕已配对' }}
      </template>
      <template v-else-if="report.missing?.length">
        本机缺少 {{ report.missing.length }} 项，未下载
        <details>
          <summary>查看缺件</summary>
          <div v-for="s in report.missing" :key="s">{{ s }}</div>
        </details>
      </template>
      <template v-else>已找到本地分件。权重内容由训练预检核验。</template>
    </div>
  </div>
</template>
<style scoped>
.inventory {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 9px;
  font-size: 13px;
}
.inventory [role='status'],
.inventory p {
  flex: 1 1 160px;
  overflow-wrap: anywhere;
  font-size: 12px;
  color: var(--muted);
  margin: 0;
}
.inventory p.error {
  color: var(--error);
}
.inventory summary {
  cursor: pointer;
  color: var(--a);
}
</style>
