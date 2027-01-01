<script setup lang="ts">
import { computed, ref } from 'vue'
import { File, Folder, FolderOpen, FolderPlus, ArrowUp, Plus, X } from '@lucide/vue'
import Modal from './Modal.vue'
import { roots, api, online, snapshot, updateRoots } from '../client'
import { roleFor, roles, resolved, suffix, acceptsDirectory } from '../flow/resources'
import type { Value } from '../flow/types'

interface Entry {
  name: string
  ref: string
  folder: boolean
}
const props = defineProps<{
  field: string
  value?: Value
  disabled?: boolean
  role?: string
  pastePath?: boolean
}>()
const emit = defineEmits<{ change: [value: Value | undefined] }>()
const multi = computed(() => props.field === 'model.search_dirs')
const values = computed<string[]>(() =>
  multi.value ? (props.value as string[]) || [] : props.value ? [String(props.value)] : [],
)
const role = computed(() => props.role || roleFor(props.field))
const list = computed(() =>
  roots.value.filter((r) => r.role === role.value || (role.value === 'restore' && r.role === 'output')),
)
const absolute = ref('')
const open = ref(false),
  busy = ref(false),
  current = ref(''),
  err = ref(''),
  offset = ref(0),
  count = ref(0),
  filter = ref('')
const entries = ref<Entry[]>([])
const shown = computed(() =>
  entries.value.filter(
    (e) =>
      (e.folder || (suffix(props.field) && e.name.toLowerCase().endsWith(suffix(props.field)))) &&
      e.name.toLowerCase().includes(filter.value.toLowerCase()),
  ),
)
async function begin() {
  open.value = true
  absolute.value = ''
  err.value = ''
  current.value = ''
  filter.value = ''
  if (!online.value) {
    err.value = '请先连接 LP-Trainer 选择本机目录'
    return
  }
  try {
    await updateRoots()
  } catch (e) {
    err.value = String(e)
  }
}
async function go(value: string, start = 0) {
  if (busy.value) return
  filter.value = ''
  err.value = ''
  if (!value) {
    current.value = ''
    return
  }
  busy.value = true
  try {
    const data = await api<{ entries: Entry[]; total: number }>(
      '/resources/browse?' + new URLSearchParams({ ref: value, offset: String(start) }),
    )
    current.value = value
    entries.value = data.entries
    offset.value = start
    count.value = data.total
  } catch (e) {
    err.value = String(e)
  } finally {
    busy.value = false
  }
}
async function pick() {
  busy.value = true
  err.value = ''
  try {
    const item = await api<{ ref: string | null }>('/resources/pick', { role: role.value })
    await updateRoots()
    busy.value = false
    if (item.ref) await go(item.ref)
  } catch (e) {
    err.value = String(e)
  } finally {
    busy.value = false
  }
}
async function bindPath() {
  if (!absolute.value.trim() || busy.value || !online.value) return
  busy.value = true
  err.value = ''
  try {
    const path = absolute.value.trim().replace(/^"(.+)"$/, '$1')
    const result = await api<{ ref: string }>('/library/reference', { field: props.field, path })
    use(result.ref)
  } catch (error) {
    err.value = error instanceof Error ? error.message : String(error)
  } finally {
    busy.value = false
  }
}
function use(value: string) {
  if (multi.value && values.value.includes(value)) {
    err.value = '已添加这个目录'
    return
  }
  emit('change', multi.value ? [...values.value, value] : value)
  open.value = false
}
function drop(v: string) {
  const next = values.value.filter((x) => x !== v)
  emit('change', next.length ? next : undefined)
}
</script>
<template>
  <div class="pick-path">
    <div v-for="(v, i) in values" :key="v + i" class="chosen-path">
      <button :id="i ? undefined : 'in-' + field" :disabled="disabled" :title="resolved(v)" @click="begin">
        <Folder :size="14" />
        <span dir="rtl">{{ resolved(v) }}</span>
      </button>
      <button :disabled="disabled" title="解除本字段绑定" @click="drop(v)"><X :size="13" /></button>
    </div>
    <button
      v-if="multi || !values.length"
      :id="values.length ? undefined : 'in-' + field"
      class="choose-path"
      :disabled="disabled"
      @click="begin"
    >
      <component :is="multi ? Plus : FolderOpen" :size="15" />
      {{ multi ? '添加目录' : suffix(field) ? '选择本地资源' : '选择本地目录' }}
    </button>
    <Modal v-if="open" :title="'选择' + roles[role] + '资源'" class="paths" @close="open = false">
      <div v-if="current" class="path-crumb">
        <button title="返回上级" :disabled="busy" @click="go(current.split('/').slice(0, -1).join('/'))">
          <ArrowUp :size="16" />
        </button>
        <span>{{ resolved(current) }}</span>
      </div>
      <p v-else>只能从已授权的本机目录中选择。</p>
      <div v-if="pastePath && !current" class="flex-row paste-path">
        <input
          aria-label="已授权的绝对路径"
          v-model="absolute"
          placeholder="粘贴已授权目录内的完整路径"
          @keydown.enter.prevent="bindPath"
        />
        <button class="outline" :disabled="!absolute.trim() || busy || !online" @click="bindPath">
          使用路径
        </button>
      </div>
      <p v-if="err" role="alert" class="error">{{ err }}</p>
      <div v-if="current">
        <input v-if="entries.length > 8" v-model="filter" aria-label="筛选本页" placeholder="筛选本页" />
        <div class="path-list">
          <button
            v-for="e in shown"
            :key="e.ref"
            :disabled="busy"
            @click="e.folder ? go(e.ref) : use(e.ref)"
          >
            <component :is="e.folder ? Folder : File" :size="16" />
            <span>{{ e.name }}</span>
          </button>
          <p v-if="!shown.length">
            {{
              acceptsDirectory(field) ? '没有更多子目录或可选文件，可选用当前目录。' : '此处没有可选文件。'
            }}
          </p>
        </div>
        <div v-if="count > 200" class="flex-row">
          <button :disabled="!offset || busy" @click="go(current, offset - 200)">上一页</button>
          <span>{{ offset + 1 }} – {{ offset + entries.length }} / {{ count }}</span>
          <button :disabled="offset + entries.length >= count || busy" @click="go(current, offset + 200)">
            下一页
          </button>
        </div>
      </div>
      <div v-else class="path-list">
        <button
          v-for="r in list"
          :key="r.id"
          :disabled="busy || !r.available || !online"
          @click="go(r.ref)"
        >
          <Folder :size="16" />
          <span>{{ resolved(r.ref) }}</span>
        </button>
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
        <button @click="open = false">取消</button>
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
