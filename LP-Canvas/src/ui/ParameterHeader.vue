<script setup lang="ts">
import { computed } from 'vue'
import { Cable, CircleHelp, RotateCcw, Star } from '@lucide/vue'
import { tx } from '../i18n/core.ts'
import { readonly } from '../flow/editor'
import { isFavorite, toggleFavorite } from '../flow/favoriteFields'
import { setField } from '../flow/fields'
import { label } from '../flow/labels'
import { defaultText, fieldExplanation, parameterHeading } from '../flow/parameterInfo'
import { promote, promotable } from '../flow/promote'
import { roleKey } from '../flow/validationMode'
import type { ParameterRow } from '../flow/parameterRows'
import type { Block } from '../flow/types'

const props = defineProps<{
  current: Block
  row: ParameterRow
  sections: boolean
  prefix: string
  controlId?: string
  expanded: boolean
}>()
defineEmits<{ toggle: [event: MouseEvent] }>()

// A favorite change is local to headings with the same field identity.
// It must never rerender unrelated native inputs or overwrite their drafts.
const favorite = computed(() => isFavorite(props.row.key))
const canPromote = computed(() => props.sections && promotable(props.current, props.row.key, props.row.f))
function context(e: MouseEvent) {
  const { current, row } = props
  if (!canPromote.value || readonly.value || !row.allowed) return
  e.preventDefault()
  promote(current, row.key, row.f)
}
</script>
<template>
  <div class="field-head" @contextmenu="context">
    <label :for="controlId">
      {{
        row.interval && row.interval.mode !== 'both'
          ? row.interval.title
          : (row.f.editorLabel ?? parameterHeading(row.key))
      }}
    </label>
    <span v-if="row.required" class="mandatory" :title="tx('必填')" aria-hidden="true">*</span>
    <button
      :title="
        tx(
          '{0} · 默认值 {1}\n{2}',
          row.required ? tx('必填') : tx('选填'),
          defaultText(row.key, row.f, row.resetValue, row.placeholder),
          fieldExplanation(row.key, row.f),
        )
      "
      :aria-label="tx('{0} 参数详情', row.f.editorLabel ?? label(row.key))"
      :aria-expanded="expanded"
      :aria-controls="expanded ? prefix + 'info-' + row.key : undefined"
      @click="$emit('toggle', $event)"
    >
      <CircleHelp :size="14" />
    </button>
    <button
      class="favorite-field"
      :aria-pressed="favorite"
      :title="favorite ? tx('取消收藏') : tx('添加到常用参数')"
      :aria-label="tx('{0} 收藏参数', row.f.editorLabel ?? label(row.key))"
      @click="toggleFavorite(row.key)"
    >
      <Star :size="14" :fill="favorite ? 'currentColor' : 'none'" />
    </button>
    <button
      v-if="canPromote"
      :disabled="readonly || !row.allowed"
      :aria-label="tx('{0} 转为输入', label(row.key === 'components.adapter' ? 'lora.dora' : row.key))"
      :title="
        row.key === 'components.adapter' ? tx('{0} 转为输入', label('lora.dora')) : tx('转为共享参数输入')
      "
      @click="promote(current, row.key, row.f)"
    >
      <Cable :size="14" />
    </button>
    <button
      v-if="row.modified && !(row.key === roleKey && row.value)"
      class="modified"
      :title="tx('恢复默认')"
      :disabled="readonly"
      @click="setField(current, row.key)"
    >
      <RotateCcw :size="12" />
    </button>
  </div>
</template>
