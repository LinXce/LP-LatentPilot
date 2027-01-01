<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { notify, specs } from '../client'
import { doc, edit, readonly } from '../flow/editor'
import { branchIndex } from '../flow/branches'
import { changeStart, type StartKind } from '../flow/startMode'
import type { Block } from '../flow/types'
import ModeButtons from './ModeButtons.vue'
const props = defineProps<{ node: Block; compact?: boolean }>()
const choices = computed(
  () =>
    [
      {
        key: 'state',
        label: tx('完整续训'),
        hint: tx('从保存点目录继续步数和优化器状态'),
        disabled: specs.value.state?.version !== 1,
      },
      {
        key: 'weights',
        label: tx('权重初始化'),
        hint: tx('从权重文件启动，步数和优化器重新开始'),
        disabled: specs.value.weights?.version !== 1,
      },
    ] as const,
)
function choose(kind: StartKind) {
  const n = branchIndex(doc.value).byId.get(props.node.id)
  if (readonly.value || !n) return
  try {
    const change = changeStart(doc.value, n, kind, specs.value)
    if (change) edit(change)
  } catch (err) {
    notify(err)
  }
}
</script>
<template>
  <ModeButtons
    class="start-mode"
    :title="tx('训练起点')"
    :choices="choices"
    :active="node.kind as StartKind"
    :disabled="readonly"
    :compact="compact"
    @choose="choose"
  />
</template>
<style scoped>
.start-mode {
  display: flex;
  margin-bottom: 6px;
}
.start-mode :deep(button) {
  flex: 1;
  padding-inline: 4px;
}
</style>
