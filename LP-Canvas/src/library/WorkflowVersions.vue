<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch, onScopeDispose } from 'vue'
import { GitBranch, History, RotateCcw, Save } from '@lucide/vue'
import { api, notify, specs } from '../client'
import { edit, openPage, switchPage, pages, pageDraft, focus, readonly } from '../flow/editor'
import { modified } from '../flow/pages'
import { id, readWorkflow } from '../flow/graph'
import { workflowDiff } from '../flow/workflowDiff'
import type { Workflow } from '../flow/types'
import ParamSelect from '../ui/ParamSelect.vue'
import { dateLabel, message, opened, fetchItem, type Item } from './state'

const props = defineProps<{ row: Item; graph: Workflow }>()
type Version = { number: number; name: string; created: number; note: string; revision: number }
const page = computed(() => pages.value.find((p) => p.binding?.id === props.row.id))
const current = computed(() => (page.value ? pageDraft(page.value) : props.graph))
const stale = computed(() => page.value && page.value.binding?.revision !== props.row.revision)
const source = computed(() =>
  page.value && modified(page.value, current.value) ? tx('未保存的页签') : tx('当前工作流'),
)
const versions = shallowRef<Version[]>([])
const note = ref(''),
  left = ref(0),
  right = ref(0),
  search = ref(''),
  messageText = ref(''),
  error = ref('')
const history = shallowRef<Workflow>(),
  other = shallowRef<Workflow>()
const more = ref(false),
  saving = ref(false),
  loading = ref(false),
  visible = ref(50),
  confirming = ref(false)
const busy = computed(() => saving.value || loading.value || page.value?.saving || readonly.value)
const changes = computed(() => {
  const next = right.value ? other.value : current.value
  if (!history.value || !next) return []
  return workflowDiff(history.value, next, specs.value)
})
const filtered = computed(() => {
  const q = search.value.trim().toLowerCase()
  return q
    ? changes.value.filter((c) => Object.values(c).some((s) => s.toLowerCase().includes(q)))
    : changes.value
})
const path = '/library/' + props.row.id + '/workflow-versions'
const controller = new AbortController()
const signal = controller.signal
const refresh = ref(0)
const timeout = () => AbortSignal.any([signal, AbortSignal.timeout(20000)])
onScopeDispose(() => controller.abort())
async function list(append = false) {
  saving.value = true
  error.value = ''
  try {
    const before = append ? versions.value.at(-1)?.number : 0
    const data = await api<{ items: Version[]; more: boolean }>(
      path + '?before=' + before,
      undefined,
      true,
      timeout(),
    )
    if (signal.aborted) return
    versions.value = append ? [...versions.value, ...data.items] : data.items
    more.value = data.more
    if (!append) {
      left.value = data.items[0]?.number ?? 0
      right.value = 0
      refresh.value++
    }
  } catch (e) {
    error.value = message(e)
  } finally {
    saving.value = false
  }
}
async function load(number: number) {
  if (!number) return
  const saved = await api<{ payload: Workflow }>(path + '?number=' + number, undefined, true, timeout())
  return readWorkflow(JSON.stringify(saved.payload))
}
watch([left, right, refresh], async ([a, b], _, cleanup) => {
  let keep = true
  cleanup(() => {
    keep = false
  })
  history.value = other.value = undefined
  confirming.value = false
  search.value = error.value = ''
  loading.value = true
  try {
    const [old, next] = await Promise.all([load(a), load(b)])
    if (keep) {
      history.value = old
      other.value = next
    }
  } catch (e) {
    if (keep) error.value = message(e)
  } finally {
    if (keep) loading.value = false
  }
})
watch([changes, search], () => {
  visible.value = 50
})
void list()
async function snapshot() {
  if (busy.value || stale.value) return
  saving.value = true
  confirming.value = false
  error.value = messageText.value = ''
  try {
    const v = await api<Version & { unchanged?: boolean }>(
      '/library/workflow-versions',
      {
        id: props.row.id,
        revision: props.row.revision,
        note: note.value,
        payload: current.value,
      },
      false,
      timeout(),
    )
    if (signal.aborted) return
    messageText.value = (v.unchanged ? tx('内容相同，沿用 v') : tx('已记为 v')) + v.number
    note.value = ''
    await list()
  } catch (e) {
    error.value = message(e)
  } finally {
    saving.value = false
  }
}
async function restore(branch: boolean) {
  const prior = history.value
  if (busy.value || !prior) return
  const { row } = props
  if (branch) {
    const name = tx('{0} · v{1} 分支', Array.from(row.name).slice(0, 88).join(''), left.value)
    notify(openPage({ ...prior, name, id: id(), revision: 1 }))
    opened.value = undefined
    return
  }
  if (stale.value) return
  if (!confirming.value) {
    confirming.value = true
    return
  }
  saving.value = true
  try {
    const latest = await fetchItem(row.id, timeout())
    if (signal.aborted || readonly.value || page.value?.saving) return
    if (
      latest.revision !== row.revision ||
      stale.value ||
      latest.kind !== 'workflow' ||
      prior.id !== props.graph.id ||
      current.value.id !== props.graph.id
    )
      throw Error(tx('工作流已更改。请刷新后重试，或将此版本打开为新分支。'))
    if (page.value) switchPage(page.value)
    else openPage(props.graph, row)
    const { nodes, edges, engine, canvas, note, target, from_run } = prior
    if (edit({ nodes, edges, engine, canvas, note, target, from_run })) {
      focus.value = { fit: true }
      opened.value = undefined
      notify(tx('已回退到 v{0}，可撤销。保存后才会更新本地工作流。', left.value))
    }
  } catch (e) {
    error.value = message(e)
  } finally {
    saving.value = confirming.value = false
  }
}
function description(v: Version) {
  return 'v' + v.number + ' · ' + (v.note || v.name) + ' · ' + dateLabel.format(v.created)
}
</script>
<template>
  <section class="workflow-versions" :aria-label="tx('工作流版本')">
    <div class="version-heading">
      <History :size="16" />
      <strong>{{ row.name }}</strong>
      <span>{{ source }}</span>
    </div>
    <div class="version-compose">
      <input
        v-model="note"
        :aria-label="tx('版本备注')"
        :placeholder="tx('版本备注（选填）')"
        maxlength="240"
        :disabled="busy || stale"
        @keydown.enter.prevent="!$event.isComposing && snapshot()"
      />
      <button class="primary" :disabled="busy || stale" @click="snapshot">
        <Save />
        {{ tx('保存版本') }}
      </button>
    </div>
    <p v-if="stale" class="error">
      {{ tx('页签和本地文件版本不同。请先保留草稿，重新打开后再保存或回退。') }}
    </p>
    <p v-else>{{ tx('只为{0}保留一份本地快照。不会改写工作流文件，也不会复制模型和图片。', source) }}</p>
    <p v-if="messageText" role="status">{{ messageText }}</p>
    <p v-if="error" class="error" role="alert">
      {{ error }}
      <button :disabled="busy" @click="list()">{{ tx('刷新版本') }}</button>
    </p>
    <template v-if="versions.length">
      <div class="version-picks">
        <label>
          {{ tx('历史版本') }}
          <ParamSelect
            :aria-label="tx('历史版本')"
            :value="left"
            :disabled="busy"
            @change="left = Number(($event.target as HTMLSelectElement).value)"
          >
            <option v-for="v in versions" :value="v.number" :key="v.number">{{ description(v) }}</option>
          </ParamSelect>
        </label>
        <label>
          {{ tx('对比对象') }}
          <ParamSelect
            :aria-label="tx('对比对象')"
            :value="right"
            :disabled="busy"
            @change="right = Number(($event.target as HTMLSelectElement).value)"
          >
            <option value="0">{{ source }}</option>
            <option v-for="v in versions" :value="v.number" :key="v.number">{{ description(v) }}</option>
          </ParamSelect>
        </label>
      </div>
      <div class="version-actions">
        <button v-if="more" class="outline" :disabled="busy" @click="list(true)">
          {{ tx('更早版本') }}
        </button>
        <button class="outline" :disabled="busy || !history" @click="restore(true)">
          <GitBranch />
          {{ tx('从 v{0} 新建分支', left) }}
        </button>
        <button class="outline" :disabled="busy || stale || !history" @click="restore(false)">
          <RotateCcw />
          {{ confirming ? tx('确认替换草稿') : tx('回退到 v{0}', left) }}
        </button>
        <button v-if="confirming" @click="confirming = false">{{ tx('取消') }}</button>
      </div>
      <p v-if="confirming" role="status">
        {{ tx('将 v{0} 载入「{1}」的页签，可用撤销恢复。保存后才写入文件。', left, row.name) }}
      </p>
      <div v-if="history" class="version-compose">
        <input
          v-model="search"
          :aria-label="tx('筛选差异')"
          :placeholder="tx('筛选节点、参数名或值')"
          type="search"
        />
        <strong>{{ tx('{0} 项差异', filtered.length) }}</strong>
      </div>
      <table v-if="filtered.length">
        <thead>
          <tr>
            <th>{{ tx('节点与参数') }}</th>
            <th>v{{ left }}</th>
            <th>{{ right ? 'v' + right : source }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(c, i) in filtered.slice(0, visible)" :key="i">
            <th scope="row">
              <small>{{ c.section }}</small>
              {{ c.title }}
              <small v-if="c.title !== c.key">{{ c.key }}</small>
            </th>
            <td>
              <div tabindex="0">{{ c.old }}</div>
            </td>
            <td>
              <div tabindex="0">{{ c.next }}</div>
            </td>
          </tr>
        </tbody>
      </table>
      <button v-if="visible < filtered.length" class="outline" @click="visible += 50">
        {{ tx('显示更多差异') }}
      </button>
      <p v-if="history && !changes.length">{{ tx('参数、连接和节点布局相同。') }}</p>
    </template>
    <p v-else-if="!busy && !error">{{ tx('尚未保存版本。保存后可以比较任意两版、回退或新建分支。') }}</p>
    <p v-if="busy" role="status">{{ tx('正在处理版本…') }}</p>
  </section>
</template>
<style scoped>
.workflow-versions {
  container-type: inline-size;
  min-width: 0;
  font-size: 13px;
  padding: 14px 0;
}
.version-heading,
.version-compose,
.version-actions {
  display: flex;
  align-items: center;
  gap: 9px;
  margin: 8px 0;
  flex-wrap: wrap;
}
.version-heading strong {
  overflow-wrap: anywhere;
}
.version-heading span {
  color: var(--a);
  margin-left: auto;
}
.version-heading svg {
  color: var(--a);
}
.version-compose input {
  flex: 1;
  min-width: 100px;
}
.workflow-versions p:not(.error),
small {
  color: var(--muted);
}
.version-picks {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  border-top: 1px solid var(--line);
  padding-top: 14px;
  margin-top: 16px;
}
.version-picks label {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 6px;
}
.version-picks select {
  width: 100%;
  min-width: 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
  margin: 10px 0;
  overflow-wrap: anywhere;
}
th,
td {
  text-align: left;
  padding: 8px;
  vertical-align: top;
  border: 1px solid var(--line);
}
thead th,
tbody th {
  background: var(--panel);
}
td > div {
  max-height: 140px;
  overflow: auto;
  white-space: pre-wrap;
  line-height: 1.5;
}
td:last-child {
  background: color-mix(in srgb, var(--a) 5%, transparent);
}
small {
  display: block;
  font-weight: 400;
  margin: 3px 0;
}
@container (max-width:520px) {
  .version-picks {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
