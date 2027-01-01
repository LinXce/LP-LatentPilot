<script setup lang="ts">
import { dateFormatter, tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, onBeforeUnmount, onMounted } from 'vue'
import { ChevronRight, RefreshCw, Search, Images, X } from '@lucide/vue'
import { api, snapshot } from '../client'
import { useSearchList } from '../ui/useSearchList'
import { display } from '../flow/labels'
import { finished, statuses, type Run } from './protocol'
import type { SamplingRun, SamplingSession } from './samplingSession'
const props = defineProps<{ session: SamplingSession; inline: boolean }>()
defineEmits<{ select: [run: SamplingRun]; close: [] }>()
const needle = computed({
  get: () => props.session.search,
  set: (v: string) => {
    props.session.search = v
  },
})
const { navigate } = useSearchList(needle)
type Row = SamplingRun & Pick<Run, 'created' | 'status'> & { output_available?: boolean }
const compact = computed(() => snapshot.value.capabilities.features.includes('sampling_inputs'))
const records = shallowRef<Row[]>([])
const date = dateFormatter({ dateStyle: 'short', timeStyle: 'short', hour12: false })
const next = ref(0),
  total = ref(0),
  error = ref(''),
  loading = ref(false)
const filtered = computed(() => {
  const text = needle.value.trim().toLowerCase()
  return records.value.filter(
    (run) =>
      !text ||
      [run.name, run.id, display(run.base_model), display(run.adapter)].some((s) =>
        s.toLowerCase().includes(text),
      ),
  )
})
let request: AbortController | undefined
function stop() {
  request?.abort()
  request = undefined
  loading.value = false
}
onBeforeUnmount(stop)
async function load(more = false) {
  stop()
  const ctrl = (request = new AbortController())
  error.value = ''
  loading.value = true
  const offset = more ? next.value : 0
  try {
    const page = await api<{ runs: Row[]; total: number }>(
      '/runs?limit=50&offset=' + offset + (compact.value ? '&sampling=true' : ''),
      undefined,
      true,
      AbortSignal.any([ctrl.signal, AbortSignal.timeout(15000)]),
    )
    if (ctrl.signal.aborted) return
    const merged = new Map((more ? records.value : []).map((run) => [run.id, run]))
    for (const run of page.runs)
      if (finished(run.status) && run.status !== 'canceled') merged.set(run.id, run)
    records.value = [...merged.values()]
    next.value = offset + page.runs.length
    total.value = page.runs.length ? page.total : next.value
  } catch (e) {
    if (!ctrl.signal.aborted) error.value = String(e)
  } finally {
    if (request === ctrl) loading.value = false
  }
}
onMounted(() => load())
</script>
<template>
  <section class="trial-picker" :class="{ inline }" :aria-label="tx('选择采样任务')" @keydown="navigate">
    <div class="picker-tools">
      <strong>{{ inline ? tx('从记录复用') : tx('选择训练任务') }}</strong>
      <label class="filter">
        <Search :size="15" />
        <input
          ref="searchField"
          v-model="needle"
          aria-keyshortcuts="Control+f Meta+f"
          :placeholder="tx('搜索任务名、底模或编号')"
          :aria-label="tx('搜索已加载的采样任务')"
        />
      </label>
      <button
        :disabled="loading"
        :title="tx('刷新任务列表')"
        :aria-label="tx('刷新采样任务')"
        @click="load()"
      >
        <RefreshCw :size="15" />
      </button>
      <button
        v-if="inline"
        :title="tx('收起训练记录')"
        :aria-label="tx('收起训练记录')"
        @click="$emit('close')"
      >
        <X :size="16" />
      </button>
    </div>
    <p v-if="!inline">
      {{
        session.mode === 'single'
          ? compact
            ? tx('沿用已结束任务的本地底模，选择一份权重试生成，或只看底模效果。')
            : tx('选择已结束的任务，再选择一份导出的权重。当前引擎不支持单独使用底模采样。')
          : tx('选择一个已结束的任务，按训练步数和强度对比权重，或查看历史矩阵。')
      }}
    </p>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <div ref="resultsList" v-if="filtered.length" class="trial-runs scroll">
      <button
        v-for="run in filtered"
        :key="run.id"
        :data-trial-run="run.id"
        :disabled="loading"
        @click="$emit('select', run)"
      >
        <Images :size="17" />
        <span class="identity-block">
          <strong :title="run.name">{{ run.name }}</strong>
          <small>
            {{ display(run.base_model) }} · {{ display(run.adapter) }} · {{ run.id.slice(0, 7) }}
          </small>
        </span>
        <span class="run-state" :class="{ missing: run.output_available === false }">
          {{ run.output_available === false ? tx('输出不可用') : statuses[run.status] }}
        </span>
        <time>{{ date.format(run.created * 1000) }}</time>
        <ChevronRight :size="16" />
      </button>
    </div>
    <div v-else-if="!loading && !error" role="status" class="empty-trials">
      <Images :size="28" />
      <strong>
        {{
          needle.trim()
            ? tx('没有匹配的已加载任务')
            : next < total
              ? tx('这一批任务尚无可选记录')
              : tx('还没有可采样的训练任务')
        }}
      </strong>
      <span v-if="!needle.trim() && next >= total">
        {{
          inline
            ? tx('可以直接从模型管理选择底模。')
            : tx('完成一次训练后，可在这里使用该任务的本地底模和导出权重。')
        }}
      </span>
    </div>
    <p v-if="loading" role="status">{{ tx('正在读取训练记录…') }}</p>
    <button v-else-if="next < total" class="older" @click="load(true)">{{ tx('加载更早的任务') }}</button>
  </section>
</template>
<style scoped>
.trial-picker {
  display: flex;
  flex-direction: column;
  width: min(100%, 1040px);
  margin-inline: auto;
  padding: var(--gutter-page);
  min-height: 0;
  overflow: auto;
}
.trial-picker.inline {
  flex: none;
  width: 100%;
  max-height: min(310px, 42%);
  padding: 16px var(--gutter-page);
  background: var(--panel);
  border-bottom: 1px solid var(--line);
  gap: 8px;
}
.inline .trial-runs {
  min-height: 0;
}
.inline .empty-trials {
  padding: 6px;
  gap: 5px;
}
.inline .empty-trials svg {
  display: none;
}
.inline .picker-tools strong {
  font-size: 13px;
}
.run-state.missing {
  color: var(--warn);
}
@container (max-width:450px) {
  .inline .picker-tools strong {
    display: none;
  }
  .inline .picker-tools .filter {
    flex: 1;
  }
}
.picker-tools {
  display: flex;
  align-items: center;
  gap: 8px;
  flex: none;
}
.picker-tools strong {
  font-size: 15px;
  flex: none;
}
.picker-tools .filter {
  min-width: 0;
  width: min(264px, 65%);
  margin: 0 0 0 auto;
}
.picker-tools button,
.older {
  color: var(--a);
}
.trial-runs {
  border-radius: var(--radius-menu);
  flex: 0 1 auto;
  min-height: 0;
  overflow: auto;
  background: var(--surface);
  border: 1px solid var(--line);
}
.trial-runs button {
  color: var(--fg);
  padding: 12px 16px;
  border-radius: 0;
  width: 100%;
  display: grid;
  grid-template-columns: 20px minmax(0, 1fr) auto auto 16px;
  text-align: left;
  gap: 14px;
}
.trial-runs button + button {
  border-top: 1px solid var(--line);
}
.trial-runs button:focus-visible {
  outline-offset: -2px;
}
.trial-runs svg {
  color: var(--muted);
}
.run-state {
  color: var(--success);
}
.trial-runs button:is(:hover, :focus-visible) {
  background: var(--raised);
  color: var(--a);
}
.identity-block {
  min-width: 0;
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 4px;
}
.identity-block > * {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.identity-block strong {
  font-weight: 600;
}
.run-state,
time,
small {
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
time,
small,
.empty-trials {
  color: var(--muted);
}
.older {
  margin: 6px auto 0;
  font-size: 13px;
}
.empty-trials {
  padding: 32px 10px;
  display: grid;
  justify-items: center;
  text-align: center;
  gap: 10px;
  font-size: 13px;
  line-height: 1.6;
}
.empty-trials strong {
  color: var(--fg);
  font-size: 14px;
}
@container (max-width: 570px) {
  .trial-runs button {
    grid-template-columns: minmax(0, 1fr) auto 16px;
    gap: 6px 10px;
    padding: 9px;
  }
  .identity-block {
    display: contents;
  }
  .identity-block small {
    grid-area: 2/1/3/3;
  }
  time {
    grid-area: 3/1/4/3;
  }
  .trial-runs svg:first-child {
    display: none;
  }
  .trial-runs svg:last-child {
    grid-area: 1/3/4/4;
  }
  .run-state {
    grid-area: 1/2/2/3;
    text-align: right;
  }
  .picker-tools {
    flex-wrap: wrap;
  }
  .picker-tools strong {
    width: 100%;
  }
  .picker-tools .filter {
    flex: 1;
  }
}
</style>
