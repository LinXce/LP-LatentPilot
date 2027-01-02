<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { Check, Database, RefreshCw, Search } from '@lucide/vue'
import { tx } from '../i18n/core'
import { notify, updateRoots } from '../client'
import { doc, edit, readonly } from '../flow/editor'
import { node } from '../flow/graph'
import { branchIndex } from '../flow/branches'
import { directoryId, resolved } from '../flow/resources'
import { exceedsCapacity } from '../flow/workflowSize'
import type { Params } from '../flow/types'
import { applyPreset } from './bindings'
import { selectedItem } from './collections'
import { available, fetchItem, message, visit } from './state'
import {
  choiceTitle,
  datasetChoices,
  selectedDataset,
  loadingChoices,
  choicesError,
  refreshChoices,
  type DatasetChoice,
} from './datasetNames'

const props = defineProps<{ host: string; current?: string; selected?: string }>()
const emit = defineEmits<{ done: [] }>()
const query = ref('')
const error = ref('')
const busy = ref(false)
const shared = computed(
  () =>
    (branchIndex(doc.value)
      .outgoing.get(props.host)
      ?.filter((e) => e.port === 'subset').length ?? 0) > 1,
)
const currentChoice = computed(() =>
  props.current ? selectedDataset(props.current, props.selected) : undefined,
)
const onlyDirectory = ref(false)
const limit = ref(50)
const normalize = (s: string) => s.normalize('NFKC').toLowerCase().replaceAll('\\', '/')
const rows = computed(() => {
  const parts = normalize(query.value).trim().split(/\s+/).filter(Boolean)
  if (!parts.length) return datasetChoices.value
  return datasetChoices.value.filter((row) => {
    const text = normalize(choiceTitle(row) + ' ' + resolved(row.ref))
    return parts.every((part) => text.includes(part))
  })
})
watch(query, () => {
  limit.value = 50
})
const controller = new AbortController()
onBeforeUnmount(() => controller.abort())

function reload() {
  error.value = ''
  void refreshChoices()
}

async function apply(row: DatasetChoice) {
  if (busy.value || !available.value || readonly.value) return
  const before = doc.value
  const target = props.host
  busy.value = true
  error.value = ''
  try {
    const [latest] = await Promise.all([fetchItem(row.id, controller.signal), updateRoots()])
    if (controller.signal.aborted || !available.value || readonly.value) return
    if (doc.value !== before || props.host !== target || node(before, target)?.kind !== 'subset')
      throw Error(tx('当前画布已经更改，请重新选择'))
    const choice = selectedItem(latest, row.index)
    const params = choice.payload as Params
    if (
      latest.kind !== 'dataset' ||
      latest.revision !== row.revision ||
      latest.collection?.paired ||
      params['data.directory'] !== row.ref ||
      choice.issues.length
    )
      throw Error(tx('条目或本机路径已更改，请刷新后重新选择'))
    const change = applyPreset(before, 'dataset', params, target, onlyDirectory.value, directoryId)
    if (exceedsCapacity(change.nodes.length, change.edges.length)) throw Error(tx('应用后将超出画布容量'))
    const nodes = change.nodes.map((n) => (n.id === target ? { ...n, dataset_id: row.id } : n))
    if (!edit({ nodes, edges: change.edges })) return
    void visit(latest)
    notify(tx('已应用「{0}{1}」，可按 Ctrl Z 撤销', choiceTitle(row), ''))
    emit('done')
  } catch (e) {
    if (!controller.signal.aborted) error.value = message(e)
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="dataset-picker" :aria-busy="busy || loadingChoices">
    <div class="flex-row">
      <label class="filter">
        <Search :size="15" />
        <input
          v-model="query"
          :placeholder="tx('搜索数据集名称或目录')"
          :aria-label="tx('搜索数据集名称或目录')"
        />
      </label>
      <button
        :title="tx('刷新')"
        :aria-label="tx('刷新')"
        :disabled="busy || loadingChoices"
        @click="reload"
      >
        <RefreshCw :size="15" />
      </button>
    </div>
    <small class="shared" v-if="shared">
      {{ tx('多个处理节点共用此数据集。只想改一个阶段时，先在数据集排布中点「单独设置」。') }}
    </small>
    <p v-if="choicesError || error" role="alert">{{ error || choicesError }}</p>
    <div class="dataset-choices">
      <button
        v-for="row in rows.slice(0, limit)"
        :key="row.id + ':' + row.index"
        :title="choiceTitle(row) + '\n' + resolved(row.ref)"
        :disabled="busy || readonly"
        :aria-pressed="currentChoice === row"
        @click="apply(row)"
      >
        <Database :size="16" />
        <span>
          <strong>{{ choiceTitle(row) }}</strong>
          <small dir="rtl">{{ resolved(row.ref) }}</small>
        </span>
        <Check class="chosen" :size="16" />
      </button>
      <p v-if="!rows.length">
        {{
          loadingChoices
            ? tx('正在读取…')
            : query
              ? tx('未找到匹配的数据集')
              : tx('还没有可用的普通数据集，可先选择本地目录。')
        }}
      </p>
      <button v-if="rows.length > limit" class="outline" @click="limit += 50">{{ tx('显示更多') }}</button>
    </div>
    <label class="choice-mode">
      <input type="checkbox" v-model="onlyDirectory" :disabled="busy" />
      {{ tx('仅替换目录') }}
    </label>
    <small>
      {{
        onlyDirectory
          ? tx('保留当前标签设置，清除与原图片绑定的调整。')
          : tx('带入所选数据集的标签和读取设置，保留节点中的训练参数。')
      }}
    </small>
  </div>
</template>
<style scoped>
.dataset-picker {
  display: grid;
  gap: 10px;
  min-width: 0;
}
.filter {
  flex: 1;
}
.dataset-choices {
  min-height: 104px;
  max-height: min(39vh, 350px);
  overflow: auto;
}
.dataset-choices button {
  width: 100%;
  justify-content: flex-start;
  text-align: left;
  min-height: 56px;
  gap: 12px;
  padding: 9px 12px;
}
.dataset-choices span {
  display: grid;
  min-width: 0;
  gap: 5px;
  flex: 1;
}
.dataset-choices strong,
.dataset-choices small {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.dataset-choices button:not([aria-pressed='true']) .chosen {
  visibility: hidden;
}
.choice-mode {
  display: flex;
  align-items: center;
  gap: 7px;
  width: fit-content;
  cursor: pointer;
}
.dataset-picker .choice-mode input[type='checkbox'] {
  width: 15px;
  height: 15px;
  min-height: 0;
  flex: none;
  margin: 0;
  padding: 0;
}
.dataset-picker small {
  color: var(--muted);
}
.dataset-picker .shared {
  color: var(--warn);
  line-height: 1.6;
}
[role='alert'] {
  color: var(--error);
}
</style>
