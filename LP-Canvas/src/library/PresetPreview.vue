<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { label, display } from '../flow/labels'
import { resolved } from '../flow/resources'
import { offline, modelKey } from '../flow/catalog'
import { modelPaths } from './bindings'
import { datasetResourceKeys, legacyOptions } from './subsets'
import type { Item } from './state'
import type { Params } from '../flow/types'
const props = defineProps<{ row: Item; trainsHoldout: boolean }>()
const legacy = computed(() => {
  if (props.row.kind !== 'dataset') return []
  const params = props.row.payload as Params
  return legacyOptions(params).map((key) =>
    params[key] === true ? label(key) : label(key) + ' ' + display(params[key]),
  )
})
const items = computed(() => {
  const settings = props.row.payload as Params
  const defaults = Object.values(offline.catalogs)[0].fields
  const model = props.row.kind === 'model'
  const fields = model ? [modelKey, ...modelPaths] : datasetResourceKeys
  return fields.flatMap((key) => {
    const value = settings[key] ?? defaults[key]?.default
    if (
      (key === 'data.caption_extension' &&
        ['fixed', 'variants', 'auto'].includes(String(settings['data.caption_format']))) ||
      value === '' ||
      value === undefined ||
      (value === false && key !== 'data.recursive') ||
      (Array.isArray(value) && !value.length)
    )
      return []
    const path = !!defaults[key]?.path || key === 'model.search_dirs'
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
  <p v-if="legacy.length" class="shelf-warn">
    {{ tx('旧预设保留了「{0}」。', legacy.join('」「')) }}
    <template v-if="trainsHoldout">
      {{ tx('单独填入当前节点后，这些图片将参与训练。请确认节点用途。') }}
    </template>
    <template v-else>{{ tx('新建节点或填充模板空位时沿用，已配置的节点保留原设置。') }}</template>
  </p>
  <p class="error" v-for="(issue, i) in row.issues" :key="i" role="alert">
    {{ tx('{0} · {1}。请编辑并重新绑定。', label(issue.field), issue.message) }}
  </p>
</template>
