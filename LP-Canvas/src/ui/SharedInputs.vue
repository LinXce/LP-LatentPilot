<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import ParamSelect from './ParamSelect.vue'
import { computed } from 'vue'
import { doc, jump, patch, edit, readonly } from '../flow/editor'
import { branchIndex } from '../flow/branches'
import { label, display } from '../flow/labels'
import { fieldsFor } from '../flow/fields'
import { epochs } from '../flow/duration'
import { unitFor, isUnit } from '../flow/parameterUnits'
import { intervalFor } from '../flow/intervals'
import { providers, shareable } from '../flow/valueLinks'
import type { Block } from '../flow/types'
const props = defineProps<{ host: Block }>()
const shared = computed(() => [...providers(doc.value, props.host)])
const sharedInterval = computed(() => shared.value.some(([key]) => intervalFor(key)))
const field = computed(() => Object.keys(props.host.params)[0])
const linked = computed(() => branchIndex(doc.value).outgoing.get(props.host.id)?.length ?? 0)
const options = computed(() => {
  const fields = fieldsFor(props.host)
  return Object.entries(fields).filter(([id, f]) => {
    if (!shareable(id, f) || (id === 'data.edits' && field.value !== id)) return false
    const unit = unitFor(id)
    if (!unit) return true
    return id === (unit === unitFor(field.value) ? field.value : unit.keys.find((k) => fields[k]))
  })
})
function optionLabel(key: string) {
  const unit = unitFor(key)
  return unit
    ? unit.label + ' · ' + unit.names.map((name) => tx(name)).join(' / ')
    : label(key) + ' · ' + key
}
function choose(e: Event) {
  const key = (e.target as HTMLSelectElement).value
  patch(props.host.id, {
    params: { [key]: key === epochs ? 1 : fieldsFor(props.host)[key].default },
    inactive: undefined,
  })
}
function disconnect(src: string) {
  edit({
    edges: doc.value.edges.filter(
      (e) => !(e.source === src && e.target === props.host.id && e.port === 'value'),
    ),
  })
}
</script>
<template>
  <div v-if="host.kind === 'value'" class="module-box">
    <div>
      {{ tx('共享字段') }}
      <ParamSelect
        :aria-label="tx('共享字段')"
        :value="field"
        :disabled="readonly || !!linked"
        @change="choose"
      >
        <option v-for="[key] in options" :key="key" :value="key">
          {{ optionLabel(key) }}
        </option>
      </ParamSelect>
    </div>
    <p class="tip">
      {{
        linked
          ? tx(
              '已接入 {0} 个节点，{1}',
              linked,
              isUnit(field) ? tx('切换单位会同步到这些节点。') : tx('断开后可更换字段。'),
            )
          : tx('从右侧「参数值」拖出连线，可接收此参数的节点左上角会显示输入端口。')
      }}
    </p>
  </div>
  <section v-else-if="shared.length" class="module-box">
    <div v-for="[key, src] in shared" :key="key" class="module-entry">
      <button @click="jump(src.id, key)">{{ label(key) }} · {{ display(src.params[key]) }}</button>
      <button :disabled="readonly" @click="disconnect(src.id)">{{ tx('断开') }}</button>
    </div>
    <p v-if="sharedInterval" class="tip">
      {{ tx('已连接的间隔由共享参数控制。点击上方参数修改数值，断开后可在此切换步数、轮次或同时触发。') }}
    </p>
  </section>
</template>
<style scoped>
select {
  width: 100%;
  margin-top: 6px;
}
</style>
