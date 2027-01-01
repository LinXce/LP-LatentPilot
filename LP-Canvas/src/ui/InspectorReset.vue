<script setup lang="ts">
import { computed, ref, toRefs } from 'vue'
import { RotateCcw } from '@lucide/vue'
import { tx } from '../i18n/core.ts'
import { patch, readonly } from '../flow/editor'
import { specs } from '../client'
import type { Block } from '../flow/types'
import type { ParameterRow } from '../flow/parameterRows'
import { roleKey } from '../flow/validationMode'
import { hasInterval } from '../flow/intervals'
import Modal from './Modal.vue'
import { fieldsFor, setField } from '../flow/fields'
import { resetOverride } from '../flow/graph'
import { label, display } from '../flow/labels'

const props = defineProps<{ current: Block; editable: ParameterRow[]; bound: Set<string> }>()
const { current, editable, bound } = toRefs(props)
const askReset = ref(false)
const cleared = computed(() => {
  const n = current.value
  const fields = fieldsFor(n)
  // Legacy imports can use an implicit engine default that differs from a new node.
  const keys = new Set(Object.keys(n.params))
  for (const row of editable.value) if (row.modified) keys.add(row.key)
  return [...keys].filter(
    (k) =>
      !bound.value.has(k) &&
      !k.startsWith('components.') &&
      !(k === roleKey && n.params[k] === true) &&
      k !== 'output.name' &&
      (n.params[k] ?? fields[k]?.default) !== resetOverride(k) &&
      k !== 'model.search_dirs' &&
      !fields[k]?.path,
  )
})
function reset() {
  if (readonly.value) return
  const n = current.value
  if (n.kind === 'value') {
    const key = Object.keys(n.params)[0]
    setField(n, key)
    askReset.value = false
    return
  }
  const params = { ...n.params }
  for (const key of cleared.value) {
    const preset = resetOverride(key)
    if (preset === undefined) delete params[key]
    else params[key] = preset
  }
  const hidden = Object.entries(n.inactive ?? {}).filter(([k]) => bound.value.has(k))
  const drafts = { ...n.drafts }
  if (hasInterval(n)) delete drafts.interval
  if (n.kind === 'runtime') delete drafts.acceleration_mode
  patch(n.id, {
    ...(n.kind === 'runtime' && specs.value.runtime?.strategies ? { acceleration: 'auto' as const } : {}),
    params,
    drafts: Object.keys(drafts).length ? drafts : undefined,
    inactive: hidden.length ? Object.fromEntries(hidden) : undefined,
  })
  askReset.value = false
}
</script>
<template>
  <button :disabled="readonly || !cleared.length" class="reset" @click="askReset = true">
    <RotateCcw :size="14" />
    {{ tx('恢复节点默认值') }}
  </button>
  <Modal v-if="askReset" :title="tx('恢复节点默认值')" @close="askReset = false">
    <p>{{ tx('仅重置当前组件的参数，保留资源绑定、输出名称和其他组件草稿。可撤销。') }}</p>
    <p v-if="current.params[roleKey]">
      {{ tx('此目录仍仅用于验证。需要改回训练时，请在「数据集用途」中切换。') }}
    </p>
    <p v-for="k in cleared" :key="k">
      {{ label(k) }}　{{ display(current.params[k] ?? fieldsFor(current)[k]?.default) }}　→　{{
        display(resetOverride(k) ?? fieldsFor(current)[k]?.default) || tx('空')
      }}
    </p>
    <template #footer>
      <button @click="askReset = false">{{ tx('取消') }}</button>
      <button class="primary" @click="reset">{{ tx('恢复默认') }}</button>
    </template>
  </Modal>
</template>
