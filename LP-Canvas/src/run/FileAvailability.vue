<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { FolderSearch } from '@lucide/vue'
import { data } from './assets'
import { fileProblem, folderProblem } from './resultInfo'
import { tab } from './state'

const props = defineProps<{ gallery?: boolean }>()
const message = computed(() => {
  const report = data.value
  if (!props.gallery || folderProblem(report)) return fileProblem(report)
  const missing = report?.file_check?.samples
  return missing ? tx('{0} 张样图不可用，已从列表中隐藏。', missing) : ''
})
const paths = computed(() => {
  const check = data.value?.file_check
  return !props.gallery && check?.directory === 'ok'
    ? [...check.exports, ...check.checkpoints, ...check.documents]
    : []
})
</script>
<template>
  <section v-if="message" class="file-availability" :aria-label="tx('本地文件状态')">
    <FolderSearch :size="16" aria-hidden="true" />
    <div>
      <strong role="status">{{ message }}</strong>
      <p v-if="folderProblem(data)">{{ tx('训练记录仍在。恢复原目录后点刷新，或从快照复制工作流。') }}</p>
      <details v-if="paths.length">
        <summary>
          {{ tx('查看不可用路径{0}', data?.file_check?.samples ? tx('（不含样图）') : '') }}
        </summary>
        <code v-for="path in paths" :key="path">{{ path }}</code>
      </details>
    </div>
    <button v-if="gallery || folderProblem(data)" class="outline" @click="tab = '快照'">
      {{ tx('查看快照') }}
    </button>
  </section>
</template>
<style scoped>
.file-availability {
  display: flex;
  align-items: flex-start;
  flex-wrap: wrap;
  gap: 6px 9px;
  padding: 9px 12px;
  margin: 6px 0;
  color: var(--warn);
  background: var(--warn-bg);
  border-inline-start: 3px solid currentColor;
  font-size: 13px;
  line-height: 1.6;
}
.file-availability svg {
  margin-top: 2px;
}
.file-availability div {
  min-width: 0;
  flex: 1 1 200px;
}
.file-availability p {
  margin: 2px 0 0;
}
.file-availability summary {
  cursor: pointer;
  width: fit-content;
}
.file-availability code {
  display: block;
  font: 12px/1.65 var(--mono);
  overflow-wrap: anywhere;
  user-select: text;
}
.file-availability button {
  align-self: center;
  font-size: 12px;
  padding: 5px 9px;
}
</style>
