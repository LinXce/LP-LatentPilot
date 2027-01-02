<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { computed, ref, onMounted, onBeforeUnmount, watch, nextTick } from 'vue'
import { File, Folder, FolderOpen, FolderPlus, ArrowUp, ArrowDown, Search, Plus, X } from '@lucide/vue'
import Modal from './Modal.vue'
import AuthorizedRoots from './AuthorizedRoots.vue'
import { roots, api, online, snapshot, updateRoots } from '../client'
import { roleFor, roles, resolved, suffix, acceptsDirectory } from '../flow/resources'
import { pairedFields } from '../flow/slider'
import type { Block, Value } from '../flow/types'
import { defineAsyncComponent } from 'vue'
import { datasetChoices, datasetName, refreshChoices, hasDatasetChoices } from '../library/datasetNames'
const DatasetChoices = defineAsyncComponent(() => import('../library/DatasetChoices.vue'))

import { usePathListing, pageSize } from './pathListing'
const props = defineProps<{
  field: string
  host?: Block
  value?: Value
  disabled?: boolean
  role?: string
  includeModels?: boolean
  pastePath?: boolean
  direct?: boolean
  controlId?: string
  controlLabel?: string
}>()
const emit = defineEmits<{ change: [value: Value | undefined]; close: [] }>()
const managed = ref(false)
const canManage = computed(
  () => props.host?.kind === 'subset' && props.field === 'data.directory' && hasDatasetChoices.value,
)
const managedName = computed(() =>
  canManage.value && props.value ? datasetName(String(props.value), props.host?.dataset_id) : '',
)
const multi = computed(() => props.field === 'model.search_dirs')
const values = computed<string[]>(() =>
  multi.value ? (props.value as string[]) || [] : props.value ? [String(props.value)] : [],
)
const role = computed(() => props.role || roleFor(props.field))
const list = computed(() =>
  roots.value.filter(
    (r) =>
      r.role === role.value ||
      (role.value === 'restore' && r.role === 'output') ||
      (props.includeModels && r.role === 'models'),
  ),
)
const absolute = ref('')
const canPaste = computed(
  () =>
    props.pastePath ||
    (snapshot.value.capabilities.features.includes('library') &&
      [
        'data.directory',
        'data.mask_directory',
        ...pairedFields,
        'model.root',
        'model.transformer',
        'model.text_encoder',
        'model.tokenizer',
        'model.vae',
        'model.search_dirs',
      ].includes(props.field)),
)
const editing = ref(-1)
const existing = computed(() => values.value[editing.value])
const existingDirectory = computed(() => {
  const value = existing.value
  if (!value) return ''
  if (suffix(props.field) && value.toLowerCase().endsWith(suffix(props.field)))
    return value.split('/').slice(0, -1).join('/')
  return value
})
let revision = 0
let pickedTab = false
function pickDatasetTab(useLibrary: boolean) {
  pickedTab = true
  managed.value = useLibrary
}

function appliedDataset() {
  dismiss()
  returnFocus(0)
}
function dismiss() {
  const wasOpen = open.value
  revision++
  open.value = false
  reset()
  busy.value = false
  if (wasOpen && props.direct) emit('close')
}
watch(
  () => [props.field, props.host?.id] as const,
  (now, old) => {
    if (now[0] !== old[0] || now[1] !== old[1]) dismiss()
  },
)
onBeforeUnmount(dismiss)
onMounted(() => {
  if (props.direct && !props.disabled) void begin(values.value.length ? 0 : -1)
})
const open = ref(false),
  busy = ref(false),
  err = ref('')
const { current, filter, offset, count, direction, filtering, extended, shown, go, reverse, reset } =
  usePathListing(() => props.field, busy, err)
const directoryRows = ref<HTMLElement>()
// Keep the existing buttons while a debounced request is in flight.
// Only reset the scroll position when displaying its new set of results.
watch(
  shown,
  () => {
    if (directoryRows.value) directoryRows.value.scrollTop = 0
  },
  { flush: 'post' },
)
async function begin(index = -1) {
  const request = ++revision
  pickedTab = false
  editing.value = index
  managed.value = canManage.value && datasetChoices.value.length > 0
  if (canManage.value)
    void refreshChoices().then(() => {
      if (request === revision && !pickedTab && !current.value && !absolute.value)
        managed.value = datasetChoices.value.length > 0
    })
  open.value = true
  absolute.value = ''
  err.value = ''
  reset()
  if (!online.value) {
    err.value = tx('请先连接 LP-Trainer 选择本机目录')
    return
  }
  busy.value = true
  try {
    await updateRoots()
  } catch (e) {
    if (request === revision) err.value = String(e)
  } finally {
    if (request === revision) busy.value = false
  }
}
async function pick() {
  const request = revision
  busy.value = true
  err.value = ''
  try {
    const item = await api<{ ref: string | null }>('/resources/pick', { role: role.value })
    await updateRoots()
    if (request !== revision) return
    busy.value = false
    if (item.ref) await go(item.ref)
  } catch (e) {
    if (request === revision) err.value = String(e)
  } finally {
    if (request === revision) busy.value = false
  }
}
async function bindPath() {
  if (!absolute.value.trim() || busy.value || !online.value) return
  const request = revision
  busy.value = true
  err.value = ''
  try {
    const path = absolute.value.trim().replace(/^"(.+)"$/, '$1')
    const field = pairedFields.includes(props.field) ? 'data.directory' : props.field
    const result = await api<{ ref: string }>('/library/reference', { field, path })
    if (request === revision) use(result.ref)
  } catch (error) {
    if (request === revision) err.value = errorMessage(error)
  } finally {
    if (request === revision) busy.value = false
  }
}
const root = ref<HTMLElement>()
function returnFocus(index: number) {
  // Binding and removing a path replace the old opener in the DOM.
  void nextTick(() => {
    const picker = root.value
    if (
      !picker ||
      open.value ||
      (document.activeElement !== document.body && !picker.contains(document.activeElement))
    )
      return
    const items = picker.querySelectorAll<HTMLButtonElement>('.chosen-path button:first-child')
    const focus =
      items[index] ?? picker.querySelector<HTMLButtonElement>('.choose-path') ?? items[items.length - 1]
    focus?.focus()
  })
}
function use(value: string) {
  if (!open.value || props.disabled) return
  if (multi.value && values.value.some((v, i) => v === value && i !== editing.value)) {
    err.value = tx('已添加这个目录')
    return
  }
  const index = editing.value < 0 ? values.value.length : editing.value
  if (existing.value !== value) {
    const next = [...values.value]
    if (editing.value < 0) next.push(value)
    else next[editing.value] = value
    emit('change', multi.value ? next : value)
  }
  dismiss()
  returnFocus(index)
}
function drop(v: string) {
  const index = values.value.indexOf(v)
  const next = values.value.filter((x) => x !== v)
  emit('change', next.length ? next : undefined)
  returnFocus(index)
}
</script>
<template>
  <div class="pick-path" ref="root">
    <template v-if="!direct">
      <div v-for="(v, i) in values" :key="v + i" class="chosen-path">
        <button
          :id="i ? undefined : controlId || 'in-' + field"
          :disabled="disabled"
          :title="resolved(v)"
          :aria-label="controlLabel ? tx('更换{0} · {1}', controlLabel, resolved(v)) : undefined"
          @click="begin(i)"
        >
          <Folder :size="14" />
          <span :dir="managedName ? 'auto' : 'rtl'">{{ managedName || resolved(v) }}</span>
        </button>
        <button :disabled="disabled" :title="tx('解除本字段绑定')" @click="drop(v)">
          <X :size="13" />
        </button>
      </div>
      <button
        v-if="multi || !values.length"
        :id="values.length ? undefined : controlId || 'in-' + field"
        class="choose-path"
        :aria-label="controlLabel ? tx('选择{0}', controlLabel) : undefined"
        :disabled="disabled"
        @click="begin()"
      >
        <component :is="multi ? Plus : FolderOpen" :size="15" />
        {{
          canManage
            ? tx('选择数据集')
            : multi
              ? tx('添加目录')
              : suffix(field)
                ? tx('选择本地资源')
                : tx('选择本地目录')
        }}
      </button>
    </template>
    <Modal
      v-if="open"
      :title="includeModels ? tx('选择微调权重') : tx('选择{0}资源', roles[role])"
      class="paths"
      @close="dismiss"
    >
      <div v-if="canManage" class="flex-row dataset-tabs">
        <button :class="{ primary: managed }" :aria-pressed="managed" @click="pickDatasetTab(true)">
          {{ tx('数据集管理') }} · {{ datasetChoices.length }}
        </button>
        <button :class="{ primary: !managed }" :aria-pressed="!managed" @click="pickDatasetTab(false)">
          <Folder :size="15" />
          {{ tx('本地目录') }}
        </button>
      </div>
      <DatasetChoices
        v-if="managed && canManage"
        :host="host!.id"
        :current="existing"
        :selected="host!.dataset_id"
        @done="appliedDataset"
      />
      <template v-else>
        <div v-if="current" class="path-crumb">
          <button
            :title="tx('返回上级')"
            :disabled="busy"
            @click="go(current.split('/').slice(0, -1).join('/'))"
          >
            <ArrowUp :size="16" />
          </button>
          <span>{{ resolved(current) }}</span>
        </div>
        <template v-else>
          <button
            class="bound-location"
            v-if="existingDirectory"
            :title="tx('定位当前绑定的目录')"
            :disabled="busy || !online"
            @click="go(existingDirectory)"
          >
            <FolderOpen :size="15" />
            <span>
              {{ tx('当前{0}　{1}', multi ? tx('待替换的目录') : tx('绑定'), resolved(existing!)) }}
            </span>
          </button>
          <p v-if="includeModels">
            {{ tx('从已授权的模型、恢复来源或训练输出目录选择 .safetensors 文件。') }}
          </p>
          <p v-else>
            {{
              tx(
                '从已授权的{0}目录选择。{1}',
                roles[role],
                multi && existing ? tx('选中后仅替换这一项。') : '',
              )
            }}
          </p>
        </template>
        <div v-if="canPaste && !current" class="flex-row paste-path">
          <input
            :aria-label="tx('已授权的绝对路径')"
            v-model="absolute"
            :placeholder="tx('粘贴已授权目录内的完整路径')"
            @keydown.enter="!$event.isComposing && bindPath()"
          />
          <button class="outline" :disabled="!absolute.trim() || busy || !online" @click="bindPath">
            {{ tx('使用路径') }}
          </button>
        </div>
        <p v-if="err" role="alert" class="error">{{ err }}</p>
        <p v-if="busy" role="status">
          {{ tx('正在读取{0}目录…', includeModels ? tx('权重') : roles[role]) }}
        </p>
        <div v-if="current">
          <div class="path-tools" v-if="extended || count > 8">
            <label class="search-field">
              <Search :size="16" />
              <input
                type="search"
                maxlength="120"
                :disabled="busy"
                v-model="filter"
                :aria-label="extended ? tx('搜索当前目录') : tx('筛选本页')"
                :placeholder="extended ? tx('搜索当前目录的全部页') : tx('筛选本页')"
                @keydown.esc="!$event.isComposing && filter && ($event.preventDefault(), (filter = ''))"
              />
            </label>
            <button
              v-if="extended"
              :aria-label="tx('按文件名首字母排序')"
              :title="direction === 'asc' ? tx('A 到 Z，点击倒序') : tx('Z 到 A，点击正序')"
              :disabled="busy"
              @click="reverse"
            >
              {{ tx('首字母') }}
              <component :is="direction === 'asc' ? ArrowUp : ArrowDown" :size="14" />
            </button>
          </div>
          <div class="path-list directory-entries" :aria-busy="filtering" ref="directoryRows">
            <button
              v-for="e in shown"
              :key="e.ref"
              :disabled="busy || filtering"
              @click="e.folder ? go(e.ref) : use(e.ref)"
            >
              <component :is="e.folder ? Folder : File" :size="16" />
              <span>{{ e.name }}</span>
            </button>
            <p v-if="filtering" role="status">{{ tx('正在搜索…') }}</p>
            <p v-else-if="!shown.length && filter.trim()">
              {{ tx('没有匹配项。') }}
              <button @click="filter = ''">{{ tx('清除筛选') }}</button>
            </p>
            <p v-else-if="!shown.length && !err">
              {{
                acceptsDirectory(field)
                  ? tx('没有更多子目录或可选文件，可选用当前目录。')
                  : tx('此处没有可选文件。')
              }}
            </p>
          </div>
          <div v-if="count > pageSize" class="flex-row">
            <button :disabled="!offset || busy || filtering" @click="go(current, offset - pageSize)">
              {{ tx('上一页') }}
            </button>
            <span>{{ offset + 1 }} – {{ Math.min(offset + pageSize, count) }} / {{ count }}</span>
            <button
              :disabled="offset + pageSize >= count || busy || filtering"
              @click="go(current, offset + pageSize)"
            >
              {{ tx('下一页') }}
            </button>
          </div>
        </div>
        <div v-else class="path-list">
          <AuthorizedRoots :items="list" v-slot="{ item: r }">
            <div class="root-choice">
              <button
                class="browse"
                :title="tx('浏览 {0}', r.path)"
                :disabled="busy || !r.available || !online"
                @click="go(r.ref)"
              >
                <Folder :size="16" />
                <span>{{ r.path }}{{ !r.available ? tx('（不可用）') : '' }}</span>
              </button>
              <button
                v-if="acceptsDirectory(field)"
                class="outline use-root"
                :title="tx('选用 {0}', r.path)"
                :disabled="busy || !r.available || !online"
                @click="use(r.ref)"
              >
                {{ tx('选用') }}
              </button>
            </div>
          </AuthorizedRoots>
          <p v-if="!list.length && !err">
            {{
              tx(
                '还没有授权{0}目录。{1}',
                roles[role],
                snapshot.capabilities.picker
                  ? tx('请点击下方的添加目录。')
                  : tx('可通过启动参数 --{0} 指定。', role),
              )
            }}
          </p>
        </div>
      </template>
      <template #footer>
        <button
          v-if="!managed && snapshot.capabilities.picker"
          :disabled="busy || !online"
          class="outline"
          @click="pick"
        >
          <FolderPlus :size="16" />
          {{ tx('添加目录') }}
        </button>
        <div class="grow" />
        <button @click="dismiss">{{ tx('取消') }}</button>
        <button
          v-if="!managed && acceptsDirectory(field)"
          class="primary"
          :disabled="!current || busy || !online"
          @click="use(current)"
        >
          {{ tx('选用当前目录') }}
        </button>
      </template>
    </Modal>
  </div>
</template>
<style scoped>
.dataset-tabs button {
  flex: 1;
}
.dataset-tabs {
  margin-bottom: 12px;
}
.path-tools {
  display: flex;
  align-items: center;
  gap: 8px;
}
.path-tools label {
  flex: 1;
}
.path-tools button {
  font-size: 13px;
  gap: 3px;
  color: var(--a);
}
.directory-entries {
  max-height: min(40dvh, 380px);
  overflow: auto;
}
.directory-entries > button {
  flex-shrink: 0;
}
.root-choice {
  display: flex;
  align-items: center;
  gap: 8px;
}
.root-choice .browse {
  min-width: 0;
  flex: 1;
  font-size: 13px;
  text-align: left;
  justify-content: flex-start;
  white-space: normal;
  overflow-wrap: anywhere;
  padding: 9px;
}
.browse svg {
  color: var(--a);
  flex: none;
}
.use-root {
  padding: 5px 10px;
  font-size: 13px;
}
.bound-location {
  width: 100%;
  text-align: left;
  white-space: normal;
  overflow-wrap: anywhere;
  justify-content: flex-start;
  background: var(--raised);
  color: var(--a);
  font-size: 13px;
}
.bound-location svg {
  flex: none;
}
.paste-path {
  gap: 8px;
}
.paste-path input {
  min-width: 0;
}
</style>
