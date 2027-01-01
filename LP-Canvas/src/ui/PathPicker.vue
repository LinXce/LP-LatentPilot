<script setup lang="ts">
import { computed, ref, onMounted, onBeforeUnmount, watch, nextTick } from 'vue'
import { File, Folder, FolderOpen, FolderPlus, ArrowUp, ArrowDown, Search, Plus, X } from '@lucide/vue'
import Modal from './Modal.vue'
import AuthorizedRoots from './AuthorizedRoots.vue'
import { roots, api, online, snapshot, updateRoots } from '../client'
import { roleFor, roles, resolved, suffix, acceptsDirectory } from '../flow/resources'
import type { Value } from '../flow/types'

import { usePathListing, pageSize } from './pathListing'
const props = defineProps<{
  field: string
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
function dismiss() {
  const wasOpen = open.value
  revision++
  open.value = false
  reset()
  busy.value = false
  if (wasOpen && props.direct) emit('close')
}
watch(() => props.field, dismiss)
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
  editing.value = index
  open.value = true
  absolute.value = ''
  err.value = ''
  reset()
  if (!online.value) {
    err.value = '请先连接 LP-Trainer 选择本机目录'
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
    const result = await api<{ ref: string }>('/library/reference', { field: props.field, path })
    if (request === revision) use(result.ref)
  } catch (error) {
    if (request === revision) err.value = error instanceof Error ? error.message : String(error)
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
    err.value = '已添加这个目录'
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
          :aria-label="controlLabel ? '更换' + controlLabel + ' · ' + resolved(v) : undefined"
          @click="begin(i)"
        >
          <Folder :size="14" />
          <span dir="rtl">{{ resolved(v) }}</span>
        </button>
        <button :disabled="disabled" title="解除本字段绑定" @click="drop(v)"><X :size="13" /></button>
      </div>
      <button
        v-if="multi || !values.length"
        :id="values.length ? undefined : controlId || 'in-' + field"
        class="choose-path"
        :aria-label="controlLabel ? '选择' + controlLabel : undefined"
        :disabled="disabled"
        @click="begin()"
      >
        <component :is="multi ? Plus : FolderOpen" :size="15" />
        {{ multi ? '添加目录' : suffix(field) ? '选择本地资源' : '选择本地目录' }}
      </button>
    </template>
    <Modal
      v-if="open"
      :title="includeModels ? '选择 LoRA / LoKr 权重' : '选择' + roles[role] + '资源'"
      class="paths"
      @close="dismiss"
    >
      <div v-if="current" class="path-crumb">
        <button title="返回上级" :disabled="busy" @click="go(current.split('/').slice(0, -1).join('/'))">
          <ArrowUp :size="16" />
        </button>
        <span>{{ resolved(current) }}</span>
      </div>
      <template v-else>
        <button
          class="bound-location"
          v-if="existingDirectory"
          title="定位当前绑定的目录"
          :disabled="busy || !online"
          @click="go(existingDirectory)"
        >
          <FolderOpen :size="15" />
          <span>当前{{ multi ? '待替换的目录' : '绑定' }}　{{ resolved(existing!) }}</span>
        </button>
        <p v-if="includeModels">从已授权的模型、恢复来源或训练输出目录选择 .safetensors 文件。</p>
        <p v-else>
          从已授权的{{ roles[role] }}目录选择。{{ multi && existing ? '选中后仅替换这一项。' : '' }}
        </p>
      </template>
      <div v-if="canPaste && !current" class="flex-row paste-path">
        <input
          aria-label="已授权的绝对路径"
          v-model="absolute"
          placeholder="粘贴已授权目录内的完整路径"
          @keydown.enter="!$event.isComposing && bindPath()"
        />
        <button class="outline" :disabled="!absolute.trim() || busy || !online" @click="bindPath">
          使用路径
        </button>
      </div>
      <p v-if="err" role="alert" class="error">{{ err }}</p>
      <p v-if="busy" role="status">正在读取{{ includeModels ? '权重' : roles[role] }}目录…</p>
      <div v-if="current">
        <div class="path-tools" v-if="extended || count > 8">
          <label>
            <Search :size="16" />
            <input
              type="search"
              maxlength="120"
              :disabled="busy"
              v-model="filter"
              :aria-label="extended ? '搜索当前目录' : '筛选本页'"
              :placeholder="extended ? '搜索当前目录的全部页' : '筛选本页'"
              @keydown.esc="!$event.isComposing && filter && ($event.preventDefault(), (filter = ''))"
            />
          </label>
          <button
            v-if="extended"
            aria-label="按文件名首字母排序"
            :title="direction === 'asc' ? 'A 到 Z，点击倒序' : 'Z 到 A，点击正序'"
            :disabled="busy"
            @click="reverse"
          >
            首字母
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
          <p v-if="filtering" role="status">正在搜索…</p>
          <p v-else-if="!shown.length && filter.trim()">
            没有匹配项。
            <button @click="filter = ''">清除筛选</button>
          </p>
          <p v-else-if="!shown.length && !err">
            {{
              acceptsDirectory(field) ? '没有更多子目录或可选文件，可选用当前目录。' : '此处没有可选文件。'
            }}
          </p>
        </div>
        <div v-if="count > pageSize" class="flex-row">
          <button :disabled="!offset || busy || filtering" @click="go(current, offset - pageSize)">
            上一页
          </button>
          <span>{{ offset + 1 }} – {{ Math.min(offset + pageSize, count) }} / {{ count }}</span>
          <button
            :disabled="offset + pageSize >= count || busy || filtering"
            @click="go(current, offset + pageSize)"
          >
            下一页
          </button>
        </div>
      </div>
      <div v-else class="path-list">
        <AuthorizedRoots :items="list" v-slot="{ item: r }">
          <div class="root-choice">
            <button
              class="browse"
              :title="'浏览 ' + r.path"
              :disabled="busy || !r.available || !online"
              @click="go(r.ref)"
            >
              <Folder :size="16" />
              <span>{{ r.path }}{{ !r.available ? '（不可用）' : '' }}</span>
            </button>
            <button
              v-if="acceptsDirectory(field)"
              class="outline use-root"
              :title="'选用 ' + r.path"
              :disabled="busy || !r.available || !online"
              @click="use(r.ref)"
            >
              选用
            </button>
          </div>
        </AuthorizedRoots>
        <p v-if="!list.length && !err">
          还没有授权{{ roles[role] }}目录。{{
            snapshot.capabilities.picker ? '请点击下方的添加目录。' : '可通过启动参数 --' + role + ' 指定。'
          }}
        </p>
      </div>
      <template #footer>
        <button
          v-if="snapshot.capabilities.picker"
          :disabled="busy || !online"
          class="outline"
          @click="pick"
        >
          <FolderPlus :size="16" />
          添加目录
        </button>
        <div class="grow" />
        <button @click="dismiss">取消</button>
        <button
          v-if="acceptsDirectory(field)"
          class="primary"
          :disabled="!current || busy || !online"
          @click="use(current)"
        >
          选用当前目录
        </button>
      </template>
    </Modal>
  </div>
</template>
<style scoped>
.path-tools,
.path-tools label {
  display: flex;
  align-items: center;
  gap: 8px;
}
.path-tools label {
  flex: 1;
  min-width: 0;
  padding-left: 9px;
  color: var(--muted);
  background: var(--surface);
  border: 1px solid var(--line);
}
.path-tools label:focus-within {
  border-color: var(--a);
  box-shadow: inset 2px 0 var(--a);
}
.path-tools input[type='search'] {
  border: 0;
  box-shadow: none;
  min-width: 0;
  width: 100%;
  padding: 7px 4px;
  font-size: 13px;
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
