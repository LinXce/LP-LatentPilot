<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { Search } from '@lucide/vue'
import type { Block } from '../flow/types'
import { doc, readonly } from '../flow/editor'
import { setField } from '../flow/fields'
import { boundKeys, parameterRows } from '../flow/parameterRows'
import { matchingRows } from '../flow/parameterSearch'
import { fieldOwner } from '../flow/preparation'
import { label } from '../flow/labels'
import { specs } from '../client'
import { users } from '../flow/branches'
import Modal from './Modal.vue'
import PathPicker from './PathPicker.vue'
import ParameterFields from './ParameterFields.vue'
import { parameterSlot } from '../flow/parameterUnits'
import AccelerationPanel from './AccelerationPanel.vue'
const props = defineProps<{ node: Block; field?: string }>()
defineEmits<{ close: []; open: [id: string] }>()
const needle = ref('')
const title = (node: Block) => node.label || specs.value[node.kind]?.title || node.kind
const all = computed(() => parameterRows(props.node))
const single = computed(() => {
  const key = props.field && parameterSlot(props.field)
  return key ? all.value.find((o) => parameterSlot(o.key) === key) : undefined
})
const fields = computed(() => (single.value ? [single.value] : matchingRows(all.value, needle.value)))
const shared = computed(() => users(doc.value, props.node.id).length)
const sources = computed(() => {
  const owner = new Map<string, Block>()
  for (const key of boundKeys(props.node)) {
    const n = fieldOwner(doc.value, props.node, key, specs.value)
    if (n.id !== props.node.id) owner.set(n.id, n)
  }
  return [...owner.values()]
})
</script>
<template>
  <PathPicker
    v-if="single?.f.path && !readonly && single.allowed"
    direct
    :field="single.key"
    :host="node"
    :value="single.value"
    @change="setField(node, single!.key, $event)"
    @close="$emit('close')"
  />
  <Modal
    v-else
    class="card-editor"
    :title="title(node) + ' · ' + (single ? label(single.key) : tx('全部参数'))"
    @close="$emit('close')"
  >
    <label v-if="!single && all.length > 5" class="filter">
      <Search :size="16" />
      <input
        type="search"
        v-model="needle"
        :aria-label="tx('筛选节点参数')"
        :placeholder="tx('搜索参数或原生字段')"
        @keydown.esc="!$event.isComposing && needle && ($event.preventDefault(), (needle = ''))"
      />
    </label>
    <p v-if="shared > 1" class="warning">{{ tx('修改会影响 {0} 个训练目标。', shared) }}</p>
    <div v-if="!single && sources.length" class="source-links">
      <span>{{ tx('由连接节点提供') }}</span>
      <button v-for="source in sources" :key="source.id" class="outline" @click="$emit('open', source.id)">
        {{ title(source) }}
      </button>
    </div>
    <AccelerationPanel v-if="!single && node.kind === 'runtime'" :node="node" />
    <ParameterFields :current="node" :fields="fields" prefix="card-" />
    <p v-if="!fields.length">{{ needle ? tx('没有匹配的参数') : tx('此节点没有独立参数') }}</p>
    <template #footer>
      <span>{{ readonly ? tx('只读快照') : tx('修改后可在画布撤销') }}</span>
      <div class="grow" />
      <button class="primary" @click="$emit('close')">{{ tx('完成') }}</button>
    </template>
  </Modal>
</template>
<style scoped>
.card-editor.modal {
  width: min(94vw, 540px);
}
.card-editor .filter {
  margin: 0 0 10px;
}
.source-links {
  display: flex;
  gap: 6px;
  align-items: center;
  flex-wrap: wrap;
  padding: 6px 0;
  font-size: 13px;
  color: var(--muted);
}
.source-links button {
  font-size: 12px;
  padding: 4px 8px;
}
.card-editor :deep(footer > span) {
  color: var(--muted);
  font-size: 12px;
}
</style>
