<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { runTime } from '../format'
import { useSearchList } from '../ui/useSearchList'
import { computed, ref, shallowRef, watch } from 'vue'
import {
  ChevronLeft,
  ChevronRight,
  ListChecks,
  LocateFixed,
  Search,
  Square,
  SquareCheck,
  SquareMinus,
  Star,
  Trash2,
} from '@lucide/vue'
import { online, snapshot } from '../client'
import { followQueueView } from './queueView'
import { display } from '../flow/labels'
import { locateRun, locating } from './locate'
import { observe, setPage } from './monitor'
import { type History, statuses, queuePageSize, finished } from './protocol'
import {
  activeCount,
  expanded,
  historyRevision,
  live,
  lost,
  page,
  queueHead,
  runs,
  selectedRunId,
  target,
  total,
} from './state'
import { historyDeletion, useHistorySelection, type HistoryRemoval } from './historyDeletion'
import QueueOrder from './QueueOrder.vue'

const emit = defineEmits<{ remove: [request: HistoryRemoval] }>()
const managed = computed(() => snapshot.value.capabilities.features.includes('queue_management'))
const locateActive = computed(
  () =>
    activeCount.value > 0 &&
    (!target.value ||
      finished(target.value.status) ||
      (target.value.status === 'queued' &&
        activeCount.value > 1 &&
        (queueHead.value
          ? target.value.id !== queueHead.value
          : live.value.length !== activeCount.value || live.value.at(-1)?.id !== target.value.id))),
)
const modes = ['全部', '排队', '历史', '收藏'] as const
const mode = ref<(typeof modes)[number]>('全部')
const query = ref('')
const { navigate } = useSearchList(
  query,
  undefined,
  () => expanded.value || !!document.activeElement?.closest('.run-panel'),
)
const offset = ref(0)
const history = shallowRef<History>()
const error = ref('')
const filtered = computed(() => mode.value === '历史' || mode.value === '收藏')
const list = computed(() => (filtered.value ? (history.value?.runs ?? []) : runs.value))
const count = computed(() => (filtered.value ? (history.value?.total ?? 0) : total.value))
const removable = computed(() => {
  const data = history.value
  if (!data) return 0
  if (data.deletable_count !== undefined) return data.deletable_count
  // Older services report only a total. Use the visible statuses when the
  // entire result fits on a single page.
  return data.total === data.runs.length ? data.runs.filter((r) => finished(r.status)).length : data.total
})
const { selecting, chosen, complete, locked, reading, selectAll, end, toggle, review, shortcut } =
  useHistorySelection(mode, query, removable, (request) => emit('remove', request))
function handleKeys(event: KeyboardEvent) {
  if (event.defaultPrevented || event.isComposing) return
  navigate(event)
  if (!event.defaultPrevented) shortcut(event)
}
const start = computed(() => (filtered.value ? offset.value : page.value))
function turn(next: number) {
  if (filtered.value) {
    history.value = undefined
    offset.value = next
  } else setPage(next)
}
watch([mode, query, historyRevision], () => {
  offset.value = 0
  history.value = undefined
  error.value = ''
})
watch([mode, offset, query, online, historyRevision], ([view, skip, search], before) => {
  if (!online.value || !filtered.value) return
  const params = new URLSearchParams({
    [view === '历史' ? 'history' : 'starred']: 'true',
    limit: String(queuePageSize),
    offset: String(skip),
    compact: 'true',
    search: search.trim(),
  })
  followQueueView<History>(
    '/runs?' + params,
    (data) => {
      if (!data.runs.length && skip) {
        offset.value = Math.max(0, Math.floor((data.total - 1) / queuePageSize) * queuePageSize)
        return
      }
      history.value = data
    },
    error,
    search !== before[2] ? 180 : 0,
  )
})
</script>
<template>
  <div class="queue-body" :class="{ filtered, selecting }" @keydown="handleKeys">
    <nav v-if="managed" class="queue-filters" :aria-label="tx('任务筛选')">
      <button v-for="v in modes" :key="v" :aria-pressed="mode === v" @click="mode = v">{{ tx(v) }}</button>
    </nav>
    <QueueOrder v-if="mode === '排队'" />
    <template v-else>
      <div v-if="filtered" class="history-tools">
        <label class="history-search">
          <Search :size="14" />
          <input
            ref="searchField"
            v-model="query"
            aria-keyshortcuts="Control+f Meta+f"
            :aria-label="tx('搜索训练记录')"
            type="search"
            maxlength="120"
            :placeholder="tx('名称、底模、编号或备注')"
          />
        </label>
        <button
          v-if="historyDeletion"
          type="button"
          :aria-pressed="selecting"
          :disabled="!online || lost"
          :title="selecting ? tx('退出多选') : tx('批量选择已结束的训练记录')"
          @click="selecting ? end() : (selecting = true)"
        >
          <ListChecks :size="15" />
          {{ selecting ? tx('取消') : tx('多选') }}
        </button>
      </div>
      <div v-if="selecting" class="history-actions">
        <button
          role="checkbox"
          :aria-checked="complete ? true : chosen.size ? 'mixed' : false"
          :aria-label="tx('全选筛选结果')"
          :title="
            removable ? tx('跨页选择 {0} 条已结束记录 (Ctrl+A)', removable) : tx('没有可删除的已结束记录')
          "
          :disabled="locked || !removable"
          @click="selectAll"
        >
          <component :is="complete ? SquareCheck : chosen.size ? SquareMinus : Square" :size="15" />
          {{ reading ? tx('读取中') : tx('全选') }}
        </button>
        <output aria-live="polite">{{ tx('已选 {0}', chosen.size) }}</output>
        <button class="delete-selection" :disabled="locked || !chosen.size" @click="review">
          <Trash2 :size="14" />
          {{ tx('删除') }}
        </button>
      </div>
      <div ref="resultsList" class="scroll" :key="mode + start">
        <button
          class="jump-live"
          v-if="!filtered && locateActive"
          :disabled="locating || lost || !online"
          @click="locateRun('head')"
        >
          <LocateFixed :size="14" />
          {{ tx('定位队首任务') }}
        </button>
        <button
          v-for="r in list"
          :key="r.id"
          class="job"
          :data-run="r.id"
          :class="{ chosen: selecting ? chosen.has(r.id) : r.id === selectedRunId }"
          :aria-current="!selecting && r.id === selectedRunId ? 'true' : undefined"
          :role="selecting ? 'checkbox' : undefined"
          :aria-checked="selecting ? chosen.has(r.id) : undefined"
          :disabled="selecting && (!finished(r.status) || locked)"
          :title="selecting && !finished(r.status) ? tx('只能删除已结束的记录') : undefined"
          @click="selecting ? toggle(r) : observe(r.id)"
        >
          <component
            v-if="selecting"
            :is="chosen.has(r.id) ? SquareCheck : Square"
            class="selected-icon"
            :size="15"
          />
          <div>
            <Star
              v-if="r.annotation?.starred"
              fill="currentColor"
              class="star"
              :size="13"
              :aria-label="tx('已收藏')"
            />
            <b :title="r.name">{{ r.name }}</b>
            <small :class="r.status">{{ statuses[r.status] }}</small>
          </div>
          <div>
            <small>{{ display(r.adapter) }} · {{ r.id.slice(0, 7) }}</small>
            <small>{{ runTime(r.created) }}</small>
          </div>
          <small v-if="r.annotation?.note" class="note-preview" :title="r.annotation.note">
            {{ r.annotation.note }}
          </small>
        </button>
        <p v-if="error" class="error">{{ error }}</p>
        <p v-else-if="!list.length" class="tip">
          {{
            lost || !online
              ? tx('等待服务连接')
              : filtered && !history
                ? tx('正在读取…')
                : filtered && query
                  ? tx('未找到匹配的记录')
                  : mode === '收藏'
                    ? tx('点击任务名旁的 ☆ 收藏任务')
                    : mode === '历史'
                      ? tx('还没有结束的训练')
                      : tx('暂无任务')
          }}
        </p>
      </div>
      <div v-if="count > queuePageSize" class="flex-row pager">
        <button :title="tx('上一页')" :disabled="!start" @click="turn(start - queuePageSize)">
          <ChevronLeft :size="15" />
        </button>
        <small>{{ 1 + start / queuePageSize }} / {{ Math.ceil(count / queuePageSize) }}</small>
        <button
          :title="tx('下一页')"
          :disabled="start + queuePageSize >= count"
          @click="turn(start + queuePageSize)"
        >
          <ChevronRight :size="15" />
        </button>
      </div>
    </template>
  </div>
</template>
<style scoped>
.queue-filters {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border-bottom: 1px solid var(--line);
  padding: 0 6px;
}
.queue-filters button {
  font-size: 12px;
  min-width: 0;
  padding: 7px 4px;
  color: var(--sub);
  border-bottom: 2px solid transparent;
}
.queue-filters button[aria-pressed='true'] {
  font-weight: 600;
  color: var(--a);
  border-bottom-color: var(--a);
  background: var(--active);
}
.history-tools,
.history-actions {
  display: flex;
  align-items: center;
  gap: 5px;
  margin: 6px 8px 0;
  min-width: 0;
  font-size: 12px;
}
.history-tools button,
.history-actions button {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
  flex: none;
  color: var(--a);
  border: 1px solid var(--line);
  padding: 5px 6px;
  border-radius: var(--radius);
}
.history-tools button[aria-pressed='true'],
.history-actions button[aria-checked='true'] {
  background: var(--active);
  border-color: var(--a);
}
.history-actions output {
  color: var(--sub);
  margin-inline: auto;
  text-align: center;
}
.history-actions .delete-selection {
  color: var(--error);
  border-color: color-mix(in srgb, var(--error) 45%, transparent);
}
.history-actions .delete-selection:enabled:hover {
  color: var(--panel);
  background: var(--error);
}
.history-search {
  display: flex;
  align-items: center;
  flex: 1;
  min-width: 0;
  position: relative;
}
.history-search svg {
  position: absolute;
  left: 8px;
  color: var(--sub);
}
.history-search input {
  width: 100%;
  padding: 6px 4px 6px 27px;
  font-size: 12px;
  min-width: 0;
}
.job small {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
}
.job b {
  margin-right: auto;
}
.star {
  color: var(--a);
  flex: none;
}
.job .note-preview {
  text-align: left;
  color: var(--sub);
}
.selecting .job {
  position: relative;
  padding-left: 31px;
  padding-right: 6px;
}
.selected-icon {
  position: absolute;
  top: 10px;
  left: 7px;
  color: var(--a);
}
@media (max-width: 800px) and (min-height: 561px), (max-width: 679px) {
  .queue-body.filtered {
    display: grid;
    grid-template-columns: min(50%, 201px) minmax(0, 1fr);
    align-items: stretch;
    gap: 0;
  }
  .filtered :is(.history-actions, .history-tools, .queue-filters) {
    grid-column: 1;
  }
  .filtered .scroll {
    grid-column: 2;
    grid-row: 1 / span 2;
    min-height: 0;
    max-height: 78px;
    padding-block: 3px;
  }
  .filtered .scroll .job {
    width: 225px;
  }
  .filtered .pager {
    grid-column: 2;
    grid-row: 3;
  }
  .filtered .history-actions,
  .filtered .history-tools {
    margin: 3px 4px;
  }
  .history-actions button,
  .history-tools button {
    padding: 4px;
  }
  .history-tools button svg {
    display: none;
  }
  .history-actions output {
    font-size: 11px;
  }
  .job .note-preview {
    white-space: nowrap;
  }
}
</style>
