<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { BookMarked } from '@lucide/vue'
import { defineAsyncComponent, ref } from 'vue'
import { canUsePresets } from '../flow/presetActions'
import type { Block, Value } from '../flow/types'
import { useNodePrompts } from './useNodePrompts'

const props = defineProps<{ node: Block; value: Value; disabled: boolean }>()
const PromptShelf = defineAsyncComponent(() => import('./PromptShelf.vue'))
const { applyPrompts, defaults, negativeLocked, structured, locked } = useNodePrompts(props)
const open = ref(false)
const emit = defineEmits<{ select: [] }>()
function pick() {
  emit('select')
  open.value = true
}
</script>
<template>
  <button
    v-if="structured"
    class="shortcut"
    :disabled="locked || !canUsePresets"
    :aria-label="tx('从提示词库选用')"
    aria-haspopup="dialog"
    :title="canUsePresets ? tx('从提示词库选择，替换或追加') : tx('请连接支持节点预设的本机引擎')"
    @click="pick"
  >
    <BookMarked :size="15" />
  </button>
  <Teleport to="body" v-if="open">
    <PromptShelf
      :apply="applyPrompts"
      :size="defaults"
      :negative-locked="negativeLocked"
      @close="open = false"
    />
  </Teleport>
</template>
<style scoped>
.shortcut {
  width: 30px;
  padding: 0;
  color: var(--a);
  border: 1px solid var(--accent-line);
  border-radius: var(--radius-sm);
  background: var(--tint-bg);
}
.shortcut:hover {
  background: var(--active);
  border-color: var(--a);
}
</style>
