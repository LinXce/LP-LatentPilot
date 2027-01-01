<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onScopeDispose, ref, shallowRef, watch } from 'vue'
import { Check, ChevronDown, ChevronLeft, ChevronRight, Plus, RefreshCw } from '@lucide/vue'
import { details, fetchItem, message, useRecords, type Item, type Kind, type Summary } from './state'
import { maxBatchJobs, type DatasetChoice } from '../flow/batch'
import { resolved } from '../flow/resources'
const props = defineProps<{ paired: boolean; picks: DatasetChoice[] }>()
const emit = defineEmits<{ choose: [item: DatasetChoice] }>()
const { list, query, loading, error, offset, total, limit, load } = useRecords(
  ref<Kind>('dataset'),
  false,
  props.paired,
)
const rows = computed(() => list.value.filter((item) => !!item.info.paired === props.paired))
const group = shallowRef<Item>(),
  picking = ref('')
const issue = ref('')
let request: AbortController | undefined
function reset() {
  request?.abort()
  group.value = undefined
  picking.value = issue.value = ''
}
watch(list, reset)
onScopeDispose(reset)
function chosen(item: Summary, index = 0) {
  return props.picks.some((p) => p.id === item.id && p.index === index)
}
function limited(item: Summary, index = 0) {
  return !chosen(item, index) && props.picks.length >= maxBatchJobs
}
function pick(item: Summary, index = 0, suffix = '') {
  emit('choose', {
    id: item.id,
    revision: item.revision,
    index,
    title: item.name + (suffix ? ' · ' + suffix : ''),
  })
}
async function expand(row: Summary) {
  if (props.paired || !(Number(row.info.groups) > 1)) return pick(row)
  const close = row.id === group.value?.id || row.id === picking.value
  reset()
  if (close) return
  picking.value = row.id
  const ctrl = (request = new AbortController())
  try {
    const item = await fetchItem(row.id, AbortSignal.any([ctrl.signal, AbortSignal.timeout(15000)]))
    if (ctrl.signal.aborted) return
    if (item.revision !== row.revision || !item.collection || item.collection.paired)
      throw Error(tx('数据集已更新，请刷新'))
    group.value = item
  } catch (e) {
    if (!ctrl.signal.aborted) issue.value = message(e)
  } finally {
    if (!ctrl.signal.aborted) picking.value = ''
  }
}
</script>
<template>
  <section class="batch-library" :aria-label="tx('选择数据集')">
    <div class="search-line">
      <input
        type="search"
        :aria-label="tx('搜索数据集')"
        v-model="query"
        maxlength="120"
        :placeholder="paired ? tx('搜索正负配对图片') : tx('搜索本地数据集')"
      />
      <button class="outline" :aria-label="tx('刷新数据集')" :disabled="loading" @click="load(offset)">
        <RefreshCw :size="15" />
      </button>
    </div>
    <p class="error" v-if="error || issue" role="alert">{{ error || issue }}</p>
    <div class="picks" :aria-busy="loading">
      <p v-if="loading">{{ tx('正在读取…') }}</p>
      <p v-else-if="!rows.length">
        {{
          total > limit
            ? tx('此页没有匹配的数据集，试试翻页或搜索。')
            : query
              ? tx('没有匹配的数据集。')
              : tx('请先在数据集管理里添加{0}。', paired ? tx('正负配对图片') : tx('普通图文数据集'))
        }}
      </p>
      <template v-else v-for="item in rows" :key="item.id">
        <button
          :aria-pressed="!paired && Number(item.info.groups) > 1 ? undefined : chosen(item)"
          :aria-expanded="!paired && Number(item.info.groups) > 1 ? group?.id === item.id : undefined"
          :disabled="(paired || !(Number(item.info.groups) > 1)) && limited(item)"
          @click="expand(item)"
        >
          <span>
            <strong>{{ item.name }}</strong>
            <small>{{ picking === item.id ? tx('正在读取…') : details(item) }}</small>
          </span>
          <ChevronDown v-if="!paired && Number(item.info.groups) > 1" :size="15" />
          <Check v-else-if="chosen(item)" :size="16" />
          <Plus v-else :size="16" />
        </button>
        <template v-if="group?.id === item.id">
          <button
            class="subchoice"
            v-for="(entry, i) in group.collection?.entries"
            :key="i"
            :aria-pressed="chosen(item, i)"
            :disabled="limited(item, i)"
            @click="pick(item, i, entry.name || String(i + 1))"
          >
            <span>
              {{ entry.name || tx('数据集 {0}', i + 1) }}
              <small>{{ resolved(String(entry.params['data.directory'] || '')) }}</small>
            </span>
            <Check v-if="chosen(item, i)" :size="16" />
            <Plus v-else :size="16" />
          </button>
        </template>
      </template>
    </div>
    <div v-if="total > limit" class="pages">
      <button
        :disabled="loading || !offset"
        :aria-label="tx('上一页')"
        @click="load(Math.max(0, offset - limit))"
      >
        <ChevronLeft />
      </button>
      {{ 1 + Math.floor(offset / limit) }} / {{ Math.ceil(total / limit) }}
      <button
        :disabled="loading || offset + limit >= total"
        :aria-label="tx('下一页')"
        @click="load(offset + limit)"
      >
        <ChevronRight />
      </button>
    </div>
  </section>
</template>
<style scoped>
.batch-library {
  min-width: 0;
}
.search-line,
.pages,
.picks button {
  display: flex;
  align-items: center;
  gap: 7px;
}
.search-line input {
  flex: 1;
  min-width: 0;
}
.search-line button {
  width: 34px;
  min-height: 34px;
  padding: 0;
}
.pages,
.picks button {
  justify-content: space-between;
}
.picks {
  border: 1px solid var(--line);
  max-height: min(42vh, 400px);
  overflow: auto;
  margin-top: 9px;
}
.picks p {
  padding: 8px;
  color: var(--muted);
}
.picks button {
  border-radius: 0;
  background: var(--surface);
  height: auto;
  text-align: left;
  white-space: normal;
  line-height: 1.5;
  width: 100%;
  font-size: 13px;
  padding: 10px 12px;
  border: 0;
  border-bottom: 1px solid var(--line);
}
.picks button:last-child {
  border-bottom: 0;
}
.picks button[aria-pressed='true'],
.picks button:hover:not(:disabled) {
  color: var(--a);
  background: var(--active);
}
.picks .subchoice {
  padding-left: 24px;
  background: var(--panel);
}
.picks span {
  overflow-wrap: anywhere;
  min-width: 0;
}
.picks small {
  color: var(--muted);
  display: block;
  font-size: 12px;
}
.picks svg {
  flex: none;
  color: var(--a);
}
</style>
