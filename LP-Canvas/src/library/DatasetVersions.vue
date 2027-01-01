<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref, shallowRef, onScopeDispose } from 'vue'
import { History } from '@lucide/vue'
import { api } from '../http'
import { message, type Item } from './state'
import { collectionOf, type Collection } from './collections'
import type { Params } from '../flow/types'
import ParamSelect from '../ui/ParamSelect.vue'
const props = defineProps<{ id: string; revision: number; changed: boolean }>()
const emit = defineEmits<{ restore: [group: Collection] }>()
type Row = { name: string; revision: number; updated: number }
const items = shallowRef<Row[]>()
const busy = ref(false),
  error = ref(''),
  selected = ref(0),
  confirm = ref(false)
const controller = new AbortController()
onScopeDispose(() => controller.abort())
function select(e: Event) {
  selected.value = Number((e.target as HTMLSelectElement).value)
  confirm.value = false
}
const path = '/library/' + props.id + '/dataset-versions'
async function load() {
  if (items.value || busy.value) return
  busy.value = true
  error.value = ''
  try {
    const result = await api<{ items: Row[] }>(path, undefined, true, controller.signal)
    items.value = result.items.filter((v) => v.revision < props.revision)
    selected.value = items.value[0]?.revision ?? 0
  } catch (e) {
    error.value = message(e)
  } finally {
    busy.value = false
  }
}
async function restore() {
  if (props.changed && !confirm.value) {
    confirm.value = true
    return
  }
  busy.value = true
  error.value = ''
  try {
    const row = await api<Item>(path + '?revision=' + selected.value, undefined, true, controller.signal)
    if (!controller.signal.aborted)
      emit('restore', row.collection ?? collectionOf('dataset', row.payload as Params))
  } catch (e) {
    error.value = message(e)
  } finally {
    busy.value = false
    confirm.value = false
  }
}
</script>
<template>
  <details class="dataset-versions" @toggle="($event.target as HTMLDetailsElement).open && load()">
    <summary>
      <History :size="14" />
      {{ tx('数据集版本 · 当前 v{0}', revision) }}
    </summary>
    <div v-if="items?.length">
      <ParamSelect :aria-label="tx('历史数据集版本')" :value="selected" :disabled="busy" @change="select">
        <option v-for="item in items" :key="item.revision" :value="item.revision">
          v{{ item.revision }} · {{ new Date(item.updated).toLocaleString() }} · {{ item.name }}
        </option>
      </ParamSelect>
      <button type="button" class="outline" :disabled="busy" @click="restore">
        {{ confirm ? tx('确认替换当前草稿') : tx('载入此版本') }}
      </button>
    </div>
    <p v-if="error" class="error">{{ error }}</p>
    <small v-else-if="busy">{{ tx('正在读取…') }}</small>
    <small v-else-if="items?.length">
      {{ tx('载入历史路径与调整规则。保存后产生新版本，已有工作流和源文件保持不变。') }}
    </small>
    <small v-else>{{ tx('下一次保存时会记录当前配置。') }}</small>
  </details>
</template>
<style scoped>
.dataset-versions {
  margin: 10px 0;
  font-size: 13px;
}
summary {
  cursor: pointer;
  color: var(--a);
}
summary svg {
  vertical-align: -2px;
  margin-right: 6px;
}
.dataset-versions > div {
  display: flex;
  gap: 10px;
  margin: 9px 0;
}
.dataset-versions > div > :first-child {
  flex: 1;
  min-width: 0;
}
small {
  margin-top: 5px;
  color: var(--muted);
  display: block;
}
</style>
