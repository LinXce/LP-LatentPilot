<script setup lang="ts">
import { computed, ref } from 'vue'
import { Check, AlertTriangle, Star } from '@lucide/vue'
import { resolved } from '../flow/resources'
import { display } from '../flow/labels'
import type { Item } from './state'
import { representative, type Entry } from './collections'
import { snapshot } from '../client'
import { useChoiceList } from './choiceList'
const props = defineProps<{ row: Item }>()
const selected = defineModel<number>({ required: true })
const list = ref<HTMLElement>()
useChoiceList(list, selected, () => props.row)
const invalid = computed(() => new Set(props.row.issues.map((issue) => issue.index)))
const model = computed(() => props.row.kind === 'model')
const fields = computed(() => Object.values(snapshot.value.catalogs)[0].fields)
function summary(entry: Entry) {
  const p = entry.params
  if (!model.value)
    return (
      (p['data.validation_only'] ? '验证' : '训练') +
      ' · ' +
      display(p['data.caption_format'] ?? fields.value['data.caption_format'].default) +
      ' · ' +
      (p['data.repeats'] ?? fields.value['data.repeats'].default) +
      ' 次'
    )
  return (
    (p['model.root'] ? '管线' : '分件') +
    ' · ' +
    Object.entries(p).reduce(
      (n, [k, v]) => (k.startsWith('model.') ? n + (Array.isArray(v) ? v.length : 1) : n),
      0,
    ) +
    ' 条路径'
  )
}
function sample(entry: Entry) {
  return resolved(representative(entry.params))
}
</script>
<template>
  <template v-if="row.collection">
    <p v-if="row.collection.note" class="resource-note">{{ row.collection.note }}</p>
    <div class="choice-heading">
      <strong>
        {{ model ? '路径组' : '数据子集' }}
        <b>{{ row.collection.entries.length }}</b>
      </strong>
      <span v-if="row.collection.entries.length > 1">
        {{ model ? '选中一组填入底模' : '按列表顺序添加全部，或选中一项单独使用' }}
      </span>
    </div>
    <div ref="list" class="collection-choices" role="group" :aria-label="model ? '选择路径组' : '选择子集'">
      <button
        v-for="(entry, i) in row.collection.entries"
        :key="i"
        :aria-pressed="i === selected"
        :aria-label="(model ? '选择路径组 ' : '选择子集 ') + entry.name"
        :title="sample(entry)"
        @click="selected = i"
      >
        <i><Check v-if="i === selected" :size="14" /></i>
        <span class="choice-info">
          <strong>{{ entry.name }}</strong>
          <Star v-if="row.collection.primary === i" :size="12" aria-label="默认" fill="currentColor" />
          <small>{{ summary(entry) }}</small>
          <span class="choice-path" dir="rtl">{{ sample(entry) }}</span>
        </span>
        <span v-if="invalid.has(i)" class="choice-issue">
          <AlertTriangle :size="14" />
          失效
        </span>
      </button>
    </div>
  </template>
</template>
