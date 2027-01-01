<script setup lang="ts">
import { computed } from 'vue'
import { label, display } from '../flow/labels'
import { resolved } from '../flow/resources'
import { offline, modelKey } from '../flow/graph'
import { modelPaths, subsetKeys } from './bindings'
import type { Item } from './state'
import type { Params } from '../flow/types'
const props = defineProps<{ row: Item }>()
const items = computed(() => {
  const settings = props.row.payload as Params
  const defaults = Object.values(offline.catalogs)[0].fields
  const model = props.row.kind === 'model'
  const fields = model ? [modelKey, ...modelPaths] : subsetKeys
  return fields.flatMap((key) => {
    const value = settings[key] ?? defaults[key]?.default
    if (
      (key === 'data.caption_extension' && settings['data.caption_format'] === 'fixed') ||
      value === '' ||
      value === undefined ||
      (value === false && key !== 'data.recursive') ||
      (Array.isArray(value) && !value.length)
    )
      return []
    const path = modelPaths.includes(key) || key === 'data.directory'
    const values = Array.isArray(value) ? value : [value]
    return [{ key, lines: values.map((v) => (path ? resolved(String(v)) : display(v))), path }]
  })
})
</script>
<template>
  <dl class="record-fields">
    <template v-for="item in items" :key="item.key">
      <dt>{{ label(item.key) }}</dt>
      <dd :class="{ 'path-value': item.path, error: row.issues.some((v) => v.field === item.key) }">
        <div v-for="(line, index) in item.lines" :key="index">{{ line }}</div>
      </dd>
    </template>
  </dl>
  <p class="error" v-for="(issue, i) in row.issues" :key="i" role="alert">
    {{ label(issue.field) }} · {{ issue.message }}。请编辑并重新绑定。
  </p>
</template>
