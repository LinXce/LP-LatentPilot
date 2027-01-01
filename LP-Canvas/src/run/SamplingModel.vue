<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { ref, shallowRef, onMounted, onBeforeUnmount, computed, watch } from 'vue'
import { Box, ArrowUpRight, RefreshCw, ChevronLeft, ChevronRight, Search } from '@lucide/vue'
import { api } from '../http'
import { display } from '../flow/labels'
import type { Item, Summary } from '../library/state'
import ParamSelect from '../ui/ParamSelect.vue'
import { chooseModel, type LocalDraft } from './samplingSession'

const props = defineProps<{ draft: LocalDraft }>()
defineEmits<{ models: [] }>()
type Page = { items: Summary[]; total: number; limit: number; offset: number }
const list = shallowRef<Page>()
const selected = shallowRef<Item>()
const group = computed(() => selected.value?.collection)
const needle = ref('')
const loading = ref(false)
const error = ref('')
let pending: AbortController | undefined
function request() {
  pending?.abort()
  pending = new AbortController()
  error.value = ''
  loading.value = true
  return pending.signal
}
function fail(reason: unknown) {
  error.value = errorMessage(reason)
  props.draft.modelIssue = error.value
}
async function pick(id: string, signal: AbortSignal, prior?: LocalDraft['model'], refresh = false) {
  const item = await api<Item>('/library/' + encodeURIComponent(id), undefined, true, signal)
  if (signal.aborted) return
  if (item.kind !== 'model' || item.id !== id) throw Error(tx('模型记录不符，请重新选择'))
  const changed = prior && item.revision !== prior.revision
  if (changed && !refresh) throw Error(tx('模型已更新，请刷新以核对新的路径组'))
  const next = prior && !changed ? prior.group : (item.collection?.primary ?? 0)
  if (next < 0 || next >= (item.collection?.entries.length ?? 1))
    throw Error(tx('找不到原来的路径组，请重新选择'))
  selected.value = item
  chooseModel(props.draft, item, next)
}
async function select(id: string) {
  const signal = request()
  props.draft.modelIssue = tx('正在读取模型')
  try {
    await pick(id, signal)
  } catch (e) {
    if (!signal.aborted) fail(e)
  } finally {
    if (!signal.aborted) loading.value = false
  }
}
async function load(offset = 0, restore = false, refresh = false) {
  const signal = request()
  const prior = props.draft.model
  if (restore) props.draft.modelIssue = tx('正在读取模型')
  const q = new URLSearchParams({ kind: 'model', offset: String(offset), q: needle.value.trim() })
  if (restore && prior) q.set('focus', prior.id)
  try {
    const page = await api<Page>('/library?' + q, undefined, true, signal)
    if (signal.aborted) return
    list.value = page
    if (!restore) return
    if (prior) {
      await pick(prior.id, signal, prior, refresh)
    } else if (page.total === 1 && page.items.length) {
      await pick(page.items[0].id, signal)
    } else props.draft.modelIssue = ''
  } catch (e) {
    if (!signal.aborted) fail(e)
  } finally {
    if (!signal.aborted) loading.value = false
  }
}
const options = computed(() => {
  const items = list.value?.items ?? []
  const current = selected.value
  return current && !items.some((i) => i.id === current.id) ? [current, ...items] : items
})
let debounce: number | undefined
watch(needle, () => {
  window.clearTimeout(debounce)
  debounce = window.setTimeout(() => load(), 240)
})
onMounted(() => load(0, true))
onBeforeUnmount(() => {
  window.clearTimeout(debounce)
  pending?.abort()
})
</script>
<template>
  <section class="model-choice" :aria-label="tx('采样底模')">
    <div class="line">
      <h3>
        <Box :size="16" />
        {{ tx('底模') }}
      </h3>
      <button class="manage" :aria-label="tx('打开模型管理')" @click="$emit('models')">
        {{ tx('模型管理') }}
        <ArrowUpRight :size="14" />
      </button>
      <button
        :aria-label="tx('刷新模型库')"
        :title="tx('刷新模型库')"
        @click="load(0, true, true)"
        :disabled="loading"
      >
        <RefreshCw :size="14" />
      </button>
    </div>
    <div class="line catalog-filter" v-if="list && (needle || list.total > 8)">
      <label class="filter">
        <Search :size="14" />
        <input
          v-model="needle"
          maxlength="120"
          :placeholder="tx('搜索模型或路径组')"
          :aria-label="tx('搜索模型或路径组')"
        />
      </label>
      <template v-if="list.total > list.limit">
        <button
          :aria-label="tx('上一页模型')"
          :disabled="loading || !list.offset"
          @click="load(list.offset - list.limit)"
        >
          <ChevronLeft :size="14" />
        </button>
        <span>{{ list.offset / list.limit + 1 }} / {{ Math.ceil(list.total / list.limit) }}</span>
        <button
          :aria-label="tx('下一页模型')"
          :disabled="loading || list.offset + list.limit >= list.total"
          @click="load(list.offset + list.limit)"
        >
          <ChevronRight :size="14" />
        </button>
      </template>
    </div>
    <template v-if="list && !options.length && !needle && !loading">
      <button class="outline first-model" @click="$emit('models')">
        <Box :size="15" />
        {{ tx('前往模型管理添加底模') }}
      </button>
    </template>
    <template v-else>
      <ParamSelect
        :value="selected?.id ?? ''"
        :disabled="loading"
        :aria-label="tx('选择底模')"
        @change="select(($event.target as HTMLSelectElement).value)"
      >
        <option value="" disabled>{{ loading ? tx('正在读取模型…') : tx('从模型管理选择底模') }}</option>
        <option v-for="item in options" :key="item.id" :value="item.id" :title="item.name">
          {{ item.name }} · {{ display(item.info.base_model) }}
        </option>
      </ParamSelect>
      <span class="hint" v-if="needle && !list?.total && !loading">{{ tx('未找到符合条件的模型') }}</span>
      <label v-if="group && selected && draft.model" class="line path-group">
        {{ tx('路径组') }}
        <ParamSelect
          :aria-label="tx('选择路径组')"
          :disabled="loading"
          :value="String(draft.model.group)"
          @change="chooseModel(draft, selected, Number(($event.target as HTMLSelectElement).value))"
        >
          <option v-for="(item, i) in group.entries" :key="i" :value="String(i)">
            {{ item.name }}{{ i === group.primary ? tx(' · 默认') : '' }}
          </option>
        </ParamSelect>
      </label>
    </template>
    <p v-if="error || (draft.modelIssue && !loading)" role="alert" class="error">
      {{ error || draft.modelIssue }}
    </p>
  </section>
</template>
<style scoped>
.model-choice {
  min-width: 0;
}
.line,
h3 {
  display: flex;
  gap: 8px;
  align-items: center;
  min-width: 0;
}
h3 {
  font-size: 14px;
  margin: 0 auto 0 0;
}
h3 svg {
  color: var(--muted);
}
button {
  color: var(--a);
}
button {
  padding: 4px;
  min-height: 26px;
  font-size: 12px;
}
.line {
  margin-bottom: 8px;
}
.first-model,
select {
  width: 100%;
  min-width: 0;
  min-height: 35px;
  font-size: 13px;
}
.path-group {
  margin: 8px 0 0;
  color: var(--muted);
  font-size: 13px;
}
.path-group select {
  flex: 1;
}
.catalog-filter {
  font-size: 12px;
}
.filter {
  flex: 1;
  min-width: 0;
}
.hint {
  font-size: 12px;
  color: var(--muted);
}
</style>
