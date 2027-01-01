<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, defineAsyncComponent, ref, shallowRef } from 'vue'
import { BookMarked, BookmarkPlus } from '@lucide/vue'
import { notify } from '../client'
import { canUsePresets } from '../flow/presetActions'
import type { PromptRow } from '../flow/types'
import type { ApplyPrompts, PromptSet, Size } from './templates'

const PromptShelf = defineAsyncComponent(() => import('./PromptShelf.vue'))
const PromptTemplateForm = defineAsyncComponent(() => import('./PromptTemplateForm.vue'))
const props = defineProps<{
  rows: PromptRow[]
  negative: string
  apply: ApplyPrompts
  disabled?: boolean
  negativeLocked?: boolean
  single?: boolean
  maxRows?: number
  size?: Size
}>()
const picking = ref(false)
const saving = shallowRef<PromptSet>()
const filled = computed(() => props.rows.filter((row) => row.prompt.trim()))
const unavailable = computed(() => (!canUsePresets.value ? tx('请连接支持节点预设的本机引擎') : ''))
function save() {
  saving.value = { rows: filled.value.map((row) => ({ ...row })), negative: props.negative }
}
function saved(_id: string, name: string) {
  saving.value = undefined
  notify(tx('已保存「{0}」，可在提示词管理中编辑', name))
}
</script>
<template>
  <div class="prompt-tools" role="group" :aria-label="tx('复用提示词')">
    <button
      type="button"
      class="outline"
      :disabled="disabled || !canUsePresets"
      :title="unavailable || tx('选择常用提示词，替换或追加')"
      @click="picking = true"
    >
      <BookMarked :size="14" />
      {{ tx('提示词库') }}
    </button>
    <button
      type="button"
      class="outline"
      :disabled="!canUsePresets"
      :title="unavailable || tx('保存已填写的提示词和尺寸')"
      @click="save"
    >
      <BookmarkPlus :size="14" />
      {{ tx('存为模板') }}
    </button>
    <Teleport to="body">
      <PromptShelf
        v-if="picking"
        :apply="apply"
        :size="size"
        :negative-locked="negativeLocked"
        :single="single"
        :max-rows="maxRows"
        :existing="filled.length"
        @close="picking = false"
      />
      <PromptTemplateForm v-if="saving" :initial="saving" @saved="saved" @close="saving = undefined" />
    </Teleport>
  </div>
</template>
<style scoped>
.prompt-tools {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.prompt-tools .outline {
  flex: 1 0 auto;
  font-size: 12px;
  padding: 6px 8px;
  gap: 5px;
  justify-content: center;
  color: var(--a);
  border-color: var(--accent-line);
}
</style>
