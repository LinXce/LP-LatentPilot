<script setup lang="ts">
import ParamSelect from './ParamSelect.vue'
import { computed } from 'vue'
import { doc, jump, patch, edit, readonly } from '../flow/editor'
import { branchIndex } from '../flow/branches'
import { label, display } from '../flow/labels'
import { fieldsFor, switchSize } from '../flow/fields'
import { epochs, isDuration, steps } from '../flow/duration'
import { isSize } from '../flow/size'
import { providers, shareable } from '../flow/valueLinks'
import type { Block } from '../flow/types'
const props = defineProps<{ host: Block }>()
const shared = computed(() => [...providers(doc.value, props.host)])
const field = computed(() => Object.keys(props.host.params)[0])
const linked = computed(() => branchIndex(doc.value).outgoing.get(props.host.id)?.length ?? 0)
const options = computed(() => {
  const fields = fieldsFor(props.host)
  const duration = isDuration(field.value) ? field.value : fields[steps] ? steps : epochs
  return Object.entries(fields).filter(
    ([id, f]) => shareable(id, f) && (!isDuration(id) || id === duration),
  )
})
function choose(e: Event) {
  const key = (e.target as HTMLSelectElement).value
  if (isSize(key) && isSize(field.value)) {
    switchSize(props.host, key)
    return
  }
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
      共享字段
      <ParamSelect aria-label="共享字段" :value="field" :disabled="readonly || !!linked" @change="choose">
        <option v-for="[key] in options" :key="key" :value="key">
          {{ isDuration(key) ? '训练总量 · 步数 / 轮次' : label(key) + ' · ' + key }}
        </option>
      </ParamSelect>
    </div>
    <p class="tip">
      {{
        linked
          ? '已接入 ' +
            linked +
            ' 个节点，' +
            (isDuration(field) ? '切换单位会同步到这些节点。' : '断开后可更换字段。')
          : '连接至节点左上角的共享参数输入，仅提供同名字段。'
      }}
    </p>
  </div>
  <section v-else-if="shared.length" class="module-box">
    <div v-for="[key, src] in shared" :key="key" class="module-entry">
      <button @click="jump(src.id, key)">{{ label(key) }} · {{ display(src.params[key]) }}</button>
      <button :disabled="readonly" @click="disconnect(src.id)">断开</button>
    </div>
  </section>
</template>
<style scoped>
select {
  width: 100%;
  margin-top: 6px;
}
</style>
