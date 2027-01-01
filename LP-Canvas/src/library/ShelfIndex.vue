<script setup lang="ts">
import { useSearchList } from '../ui/useSearchList'
import { dateFormatter, tx } from '../i18n/core.ts'
import { computed } from 'vue'
import {
  ArrowDown,
  ArrowUp,
  Box,
  ChevronLeft,
  ChevronRight,
  Database,
  RefreshCw,
  Search,
  Workflow,
  X,
} from '@lucide/vue'
import { criteria, type SortField, type SortOrder } from './order'
import { canOrder, dateLabel, details, titles, type Summary, type Kind } from './state'

const props = defineProps<{
  kind: Kind
  items: Summary[]
  active: string
  offset: number
  total: number
  limit: number
  loading: boolean
  openOnEnter?: boolean
  focusSearch?: boolean
  order: SortOrder
}>()
const emit = defineEmits<{
  sort: [field: SortField]
  select: [id: string]
  activate: [id: string]
  page: [offset: number]
  refresh: []
}>()
const query = defineModel<string>({ required: true })
const field = computed(() => props.order.split(':')[0])
const ascending = computed(() => props.order.endsWith(':asc'))
const title = computed(() => titles[props.kind])
const { navigate, clear } = useSearchList(
  query,
  () => [props.active, props.offset, props.order],
  () => !document.activeElement?.closest('.dataset-gallery'),
)
const compactDate = dateFormatter({
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
})
const icons = { model: Box, dataset: Database, workflow: Workflow }
// Active/hover/loading updates must not reformat a page of dates and labels.
const rows = computed(() =>
  props.items.map((item) => {
    const time = field.value === 'accessed' && item.accessed
    return {
      item,
      detail: details(item),
      accessed: time ? tx('访问于 {0}', dateLabel.format(time)) : '',
      short: time ? compactDate.format(time) : '',
    }
  }),
)
const hint = computed(() => {
  if (!canOrder.value) return props.kind === 'workflow' ? tx('搜索工作流名称') : tx('搜索名称、组名、备注')
  return props.kind === 'workflow' ? tx('搜索名称或拼音首字母') : tx('名称、组名、备注、首字母')
})
const direction = computed(() =>
  field.value === 'name'
    ? ascending.value
      ? tx('A 到 Z')
      : tx('Z 到 A')
    : ascending.value
      ? tx('最早在前')
      : tx('最近在前'),
)
</script>
<template>
  <div class="shelf-index" @keydown="navigate">
    <div class="shelf-filter">
      <div class="shelf-search search-field">
        <Search aria-hidden="true" />
        <input
          ref="searchField"
          :autofocus="focusSearch"
          v-model="query"
          maxlength="120"
          type="search"
          :placeholder="hint"
          :aria-label="tx('搜索{0}', title)"
          aria-keyshortcuts="Control+f Meta+f"
          :title="canOrder ? tx('Ctrl+F 搜索全部条目，多个关键词用空格分开') : tx('Ctrl+F 搜索')"
          @keydown.enter="
            openOnEnter &&
            !$event.isComposing &&
            !loading &&
            query.trim() &&
            items.length &&
            emit('activate', active || items[0].id)
          "
        />
        <button
          v-if="query"
          type="button"
          class="clear-query"
          :aria-label="tx('清空{0}搜索', title)"
          @click="clear"
        >
          <X />
        </button>
      </div>
      <button
        class="shelf-refresh"
        :title="tx('刷新资源库')"
        :aria-label="tx('刷新资源库')"
        :disabled="loading"
        @click="emit('refresh')"
      >
        <RefreshCw />
      </button>
    </div>
    <div v-if="canOrder" class="shelf-order" role="group" :aria-label="tx('{0}排序', title)">
      <button
        v-for="criterion in criteria"
        :key="criterion.field"
        type="button"
        :aria-pressed="field === criterion.field"
        :aria-label="tx('按{0}排序', criterion.label)"
        :title="
          field === criterion.field
            ? tx('{0}，再次点击反转顺序', direction)
            : criterion.field === 'name'
              ? tx('按拼音首字母和数字顺序排列')
              : criterion.field === 'accessed'
                ? tx('最近查看或使用的排在前面')
                : tx('最近修改的排在前面')
        "
        @click="emit('sort', criterion.field)"
      >
        {{ criterion.label }}
        <component
          :is="ascending ? ArrowUp : ArrowDown"
          v-if="field === criterion.field"
          aria-hidden="true"
        />
      </button>
    </div>
    <div v-else class="shelf-old">{{ tx('此服务仅按最近更新排列') }}</div>
    <div ref="resultsList" class="shelf-list" :aria-label="tx('{0}列表', title)" :aria-busy="loading">
      <button
        v-for="{ item, detail, accessed, short } in rows"
        :key="item.id"
        :aria-current="item.id === active"
        :title="item.name + ' · ' + detail"
        :disabled="loading && !active"
        @click="emit('select', item.id)"
        @dblclick="emit('activate', item.id)"
        @keydown.enter="
          openOnEnter && !$event.isComposing && ($event.preventDefault(), emit('activate', item.id))
        "
      >
        <b class="shelf-initial" v-if="field === 'name'" aria-hidden="true">
          {{ item.initial?.match(/^[a-z]$/i) ? item.initial.toUpperCase() : '#' }}
        </b>
        <component :is="icons[kind]" v-else aria-hidden="true" />
        <span>
          <strong>{{ item.name }}</strong>
          <small v-if="field === 'accessed'">
            <template v-if="accessed">
              <time class="shelf-date">{{ accessed }}</time>
              <time class="shelf-compact-date" :title="accessed">{{ short }}</time>
            </template>
            <template v-else>{{ tx('尚未访问') }}</template>
          </small>
          <small v-else>{{ detail }}</small>
        </span>
      </button>
      <p v-if="!items.length && !loading">
        {{ query.trim() ? tx('没有匹配的{0}', title) : tx('还没有保存的{0}', title) }}
      </p>
    </div>
    <div class="shelf-pager">
      <span role="status" aria-live="polite">
        {{
          total <= limit
            ? tx('{0} 项', (query.trim() ? tx('匹配 ') : tx('共 ')) + total)
            : offset + 1 + ' – ' + Math.min(total, offset + limit) + ' / ' + total
        }}
      </span>
      <template v-if="total > limit">
        <div class="grow" />
        <button
          :disabled="!offset || loading"
          :aria-label="tx('上一页')"
          @click="emit('page', offset - limit)"
        >
          <ChevronLeft />
        </button>
        <button
          :disabled="offset + limit >= total || loading"
          :aria-label="tx('下一页')"
          @click="emit('page', offset + limit)"
        >
          <ChevronRight />
        </button>
      </template>
    </div>
  </div>
</template>
