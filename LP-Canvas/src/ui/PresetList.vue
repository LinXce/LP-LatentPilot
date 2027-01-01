<script setup lang="ts">
import { errorMessage } from '../format'
import { computed, ref, shallowRef, watch, onBeforeUnmount } from 'vue'
import { Plus, Search, Blocks, Box, Trash2, Check, ChevronLeft, ChevronRight } from '@lucide/vue'
import { api, notify, snapshot, specs } from '../client'
import { boundKeys } from '../flow/parameterRows'
import { fieldsFor } from '../flow/fields'
import { doc, edit, focus, insertFragment, readonly, selected, view, viewport } from '../flow/editor'
import { applyPreset } from '../flow/presets'
import { freeColumnY, detailHeight, height } from '../flow/dimensions'
import { bounds } from '../flow/visual'
import { projectBundles } from '../flow/subflows'
import { readWorkflow } from '../flow/graph'
import { label, display } from '../flow/labels'
import type { PresetRequest } from '../flow/presetActions'
import type { Block, Workflow } from '../flow/types'
import Modal from './Modal.vue'
import ParamSelect from './ParamSelect.vue'
import { attachedTitle } from './presetTitles'

interface Item {
  id: string
  revision: number
  name: string
  info: { titles: string[]; node_kind: string; nodes: number; parameters: number }
}
interface Results {
  total: number
  offset: number
  limit: number
  items: Item[]
}
const props = defineProps<{ request: PresetRequest; target?: Block }>()
const emit = defineEmits<{ close: [] }>()
const search = ref(''),
  sort = ref('accessed'),
  kind = ref(props.target?.kind ?? '')
const result = shallowRef<Results>(),
  chosen = shallowRef<Item>(),
  flow = shallowRef<Workflow>()
const error = ref(''),
  loading = ref(false),
  busy = ref(false),
  confirming = ref(false)
const wanted = ref(new Set<string>())
const bound = computed(() => (props.target ? boundKeys(props.target) : new Set<string>()))
const stale = computed(
  () =>
    readonly.value || doc.value.id !== props.request.page || doc.value.revision !== props.request.revision,
)
let listToken = 0,
  entryToken = 0,
  timer = 0
function reset() {
  ++entryToken
  error.value = ''
  chosen.value = undefined
  flow.value = undefined
  confirming.value = false
}
async function page(offset = 0) {
  const token = ++listToken
  reset()
  loading.value = true
  try {
    const query = new URLSearchParams({
      kind: 'preset',
      node_kind: kind.value,
      q: search.value.trim(),
      sort: sort.value,
      offset: String(offset),
    })
    const data = await api<Results>('/library?' + query)
    if (token !== listToken) return
    if (!data.items.length && offset && data.total) return void page(Math.max(0, offset - data.limit))
    result.value = data
    if (data.items.length) void choose(data.items[0])
  } catch (e) {
    if (token === listToken) {
      result.value = undefined
      error.value = errorMessage(e)
    }
  } finally {
    if (token === listToken) loading.value = false
  }
}
watch([search, sort, kind], () => {
  window.clearTimeout(timer)
  ++listToken
  reset()
  loading.value = true
  timer = window.setTimeout(() => void page(), 160)
})
onBeforeUnmount(() => {
  window.clearTimeout(timer)
  ++listToken
  ++entryToken
})
async function choose(item: Item) {
  reset()
  const token = ++entryToken
  chosen.value = item
  try {
    const entry = await api<Item & { kind: string; payload: Workflow }>('/library/' + item.id)
    if (token !== entryToken) return
    if (entry.kind !== 'preset' || entry.revision !== item.revision) throw Error('预设已更改，请刷新后再试')
    const w = readWorkflow(JSON.stringify(entry.payload))
    if (!w.nodes.length || w.nodes.some((n) => specs.value[n.kind]?.version !== n.version))
      throw Error('请更新不兼容的节点版本')
    if (props.target && (w.nodes.length !== 1 || w.nodes[0].kind !== props.target.kind))
      throw Error('节点类型不匹配')
    wanted.value = new Set(Object.keys(w.nodes[0].params).filter((k) => !bound.value.has(k)))
    flow.value = w
  } catch (e) {
    if (token === entryToken) error.value = errorMessage(e)
  }
}
const binding = (item: Item) => ({ id: item.id, revision: item.revision })
async function remove() {
  if (!chosen.value || busy.value) return
  if (!confirming.value) {
    confirming.value = true
    return
  }
  busy.value = true
  try {
    await api('/library/remove', binding(chosen.value))
    await page(result.value?.offset ?? 0)
  } catch (e) {
    error.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
function placement(w: Workflow) {
  const b = bounds(w.nodes)
  const first = w.nodes[0]
  const proxy = projectBundles(w, specs.value).members.get(first.id)?.proxy ?? first
  const { x, y, zoom } = view.value
  const at = {
    x: Math.round((viewport.value.w / 2 - x) / zoom - b.w / 2),
    y: Math.round((viewport.value.h / 2 - y) / zoom - b.h / 2),
  }
  const box = {
    ...first,
    ...at,
    card_width: Math.max(b.w, proxy.card_width ?? 0),
    [detailHeight]: Math.max(b.h, height(proxy)),
  }
  const current = doc.value
  const existing = [
    ...current.nodes,
    ...Array.from(projectBundles(current, specs.value).groups.values(), (g) => g.proxy),
  ]
  return { x: at.x - b.x, y: freeColumnY(existing, box) - b.y }
}
function use() {
  const item = chosen.value,
    w = flow.value,
    n = props.target
  if (!item || !w || busy.value || stale.value) return
  try {
    if (n) {
      const source = w.nodes[0]
      const params = Object.fromEntries(
        Object.entries(source.params).filter(([key]) => wanted.value.has(key)),
      )
      const next = applyPreset(
        doc.value,
        n,
        { ...source, params },
        fieldsFor(n),
        bound.value,
        snapshot.value,
      )
      if (!edit({ nodes: doc.value.nodes.map((old) => (old.id === n.id ? next : old)) })) return
    } else {
      if (!insertFragment(w, placement(w))) return
      focus.value = { id: selected.value[0] }
    }
    void api('/library/visit', binding(item)).catch(() => notify('已使用预设，最近使用时间未能更新'))
    emit('close')
    notify((n ? '已应用' : '已添加') + '「' + item.name + '」，可按 Ctrl + Z 撤销')
  } catch (e) {
    error.value = errorMessage(e)
  }
}
void page()
</script>
<template>
  <Modal
    :title="target ? '应用预设 · ' + attachedTitle(target) : '我的预设'"
    class="preset-window presets"
    :close-locked="busy"
    @close="emit('close')"
  >
    <section class="preset-main">
      <div class="preset-tools">
        <label class="preset-filter search-field">
          <Search :size="15" />
          <input v-model="search" maxlength="120" placeholder="搜索名称或节点" aria-label="搜索预设" />
        </label>
        <ParamSelect
          v-if="!target"
          :value="kind"
          aria-label="预设类别"
          @change="kind = ($event.target as HTMLSelectElement).value"
        >
          <option value="">全部类型</option>
          <option value="bundle">子工作流</option>
          <option v-for="(s, k) in specs" :key="k" :value="k">{{ s.title }}</option>
        </ParamSelect>
        <ParamSelect
          :value="sort"
          aria-label="预设排序"
          @change="sort = ($event.target as HTMLSelectElement).value"
        >
          <option value="accessed">最近使用</option>
          <option value="updated">最近保存</option>
          <option value="name">名称排序</option>
        </ParamSelect>
      </div>
      <div v-if="loading" role="status" class="empty">正在读取预设…</div>
      <div v-else-if="!result?.items.length" class="empty">
        <Blocks :size="25" />
        <strong>{{ search || kind ? '没有匹配的预设' : '还没有预设' }}</strong>
        <p>右键单个节点保存参数，或框选多个节点保存子工作流。</p>
      </div>
      <div v-else class="preset-split">
        <div class="preset-items" aria-label="预设列表">
          <button
            v-for="item in result.items"
            :key="item.id"
            :aria-pressed="chosen?.id === item.id"
            :disabled="busy"
            @click="choose(item)"
          >
            <component :is="item.info.node_kind === 'bundle' ? Blocks : Box" :size="16" />
            <span>
              <b>{{ item.name }}</b>
              <small>
                {{ item.info.nodes > 1 ? item.info.nodes + ' 个节点' : item.info.titles[0] }} ·
                {{ item.info.parameters }} 项设置
              </small>
            </span>
          </button>
        </div>
        <div class="preset-detail">
          <h4>{{ chosen?.name }}</h4>
          <p v-if="target">仅更改勾选项。已连接的参数由来源节点控制。</p>
          <p v-else>添加独立副本，保留原来的训练目标。路径和外部输入需重新设置。</p>
          <section v-for="n in flow?.nodes" :key="n.id">
            <h5>{{ attachedTitle(n) }}</h5>
            <p v-if="!Object.keys(n.params).length">沿用默认值或连线</p>
            <label
              v-for="(v, k) in n.params"
              :key="k"
              class="preset-option"
              :title="k + ' · ' + JSON.stringify(v)"
            >
              <input v-if="target" type="checkbox" v-model="wanted" :value="k" :disabled="bound.has(k)" />
              <span>{{ label(k) }}</span>
              <small v-if="target && bound.has(k)">由连线提供</small>
              <b>{{ display(v) || '未设置' }}</b>
            </label>
          </section>
        </div>
      </div>
      <div v-if="result && result.total > result.limit" class="pager">
        <button
          :disabled="!result.offset || loading || busy"
          aria-label="上一页预设"
          @click="page(result.offset - result.limit)"
        >
          <ChevronLeft :size="15" />
        </button>
        {{ result.offset + 1 }} – {{ result.offset + result.items.length }} / {{ result.total }}
        <button
          :disabled="result.offset + result.limit >= result.total || loading || busy"
          aria-label="下一页预设"
          @click="page(result.offset + result.limit)"
        >
          <ChevronRight :size="15" />
        </button>
      </div>
      <p v-if="error || stale" role="alert" class="problem">
        {{ error || '当前工作流已更改，请重新打开。' }}
        <button @click="page()">刷新</button>
      </p>
    </section>
    <template #footer>
      <button v-if="chosen" class="remove-preset" :disabled="busy" @click="remove">
        <Trash2 :size="15" />
        {{ confirming ? '确认删除预设' : '删除预设' }}
      </button>
      <button v-if="confirming" @click="confirming = false">保留</button>
      <span class="grow" />
      <button
        class="primary"
        :disabled="confirming || stale || busy || !flow || (!!target && !wanted.size)"
        @click="use"
      >
        <component :is="target ? Check : Plus" :size="15" />
        {{ target ? '应用到此节点' : '添加到画布' }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.preset-tools,
.pager {
  display: flex;
  align-items: center;
  gap: 9px;
}
.preset-tools .preset-filter {
  min-width: 0;
  flex: 1;
}
.preset-tools select {
  width: auto;
  max-width: 25%;
}
.preset-split {
  display: grid;
  border-radius: var(--radius-menu);
  overflow: clip;
  grid-template-columns: minmax(180px, 38%) 1fr;
  height: min(390px, 47vh);
  border: 1px solid var(--line);
}
.preset-items,
.preset-detail {
  min-width: 0;
  overflow: auto;
  background: var(--surface);
  padding: 8px;
}
.preset-items {
  border-right: 1px solid var(--line);
  background: var(--panel);
}
.preset-items button {
  display: flex;
  align-items: center;
  gap: 9px;
  text-align: left;
  width: 100%;
  padding: 10px;
  border: 1px solid transparent;
  color: var(--fg);
}
.preset-items button[aria-pressed='true'] {
  border-color: var(--a);
  color: var(--a);
  background: var(--raised);
}
.preset-items svg {
  flex-shrink: 0;
  color: var(--a);
}
.preset-items span {
  min-width: 0;
}
.preset-items b,
.preset-items small {
  display: block;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.preset-items small {
  font-size: 12px;
  margin-top: 5px;
  color: var(--muted);
}
.preset-detail {
  padding: 14px;
}
.preset-detail h4 {
  overflow-wrap: anywhere;
}
h5 {
  font-size: 13px;
  margin: 14px 0 4px;
  color: var(--a);
}
.empty,
.pager {
  justify-content: center;
  color: var(--muted);
}
.empty {
  padding: 48px 12px;
  display: grid;
  place-items: center;
  gap: 10px;
}
.remove-preset {
  color: var(--error);
  border: 1px solid currentColor;
}
@media (max-width: 620px) {
  .preset-split {
    height: 55vh;
    grid-template-columns: 1fr;
    grid-template-rows: 36% 1fr;
  }
  .preset-items {
    border-right: none;
    border-bottom: 1px solid var(--line);
  }
  .preset-tools {
    flex-wrap: wrap;
  }
  .preset-tools .preset-filter {
    flex-basis: 100%;
  }
  .preset-tools select {
    max-width: 45%;
  }
}
</style>
