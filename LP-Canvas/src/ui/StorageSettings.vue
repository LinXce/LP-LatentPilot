<script setup lang="ts">
import { computed, onScopeDispose, ref, shallowRef, watch } from 'vue'
import { Copy, RefreshCw, Trash2 } from '@lucide/vue'
import { api, online, snapshot } from '../client'
import { bytes, errorMessage } from '../format'
import {
  ages,
  encodings,
  groups,
  type Shared,
  type Preview,
  type StorageInfo,
  type Cleaned,
} from './storage'
import ParamSelect from './ParamSelect.vue'
import WorkflowStorage from './WorkflowStorage.vue'
import Modal from './Modal.vue'

const enabled = computed(() => online.value && snapshot.value.capabilities.features.includes('storage'))
const info = shallowRef<StorageInfo>()
const days = ref(30)
const kinds = ref<Shared[]>([...encodings])
const preview = shallowRef<Preview>()
const error = ref('')
const status = ref('')
const busy = ref<'scan' | 'preview' | 'clean'>()
const copied = ref('')
const visible = ref(10)
const total = computed(() => Object.values(info.value?.groups ?? {}).reduce((sum, v) => sum + v.bytes, 0))
const shared = computed(() => encodings.reduce((sum, k) => sum + (info.value?.groups[k].bytes ?? 0), 0))
const rows = computed(() =>
  (Object.keys(groups) as (keyof typeof groups)[])
    .map((key) => ({ key, title: groups[key], ...info.value!.groups[key] }))
    .filter((r) => r.files)
    .sort((a, b) => b.bytes - a.bytes),
)
const chosen = computed(() => kinds.value.map((k) => groups[k]).join('、'))
let request = 0
onScopeDispose(() => ++request)

async function perform(action: NonNullable<typeof busy.value>) {
  const id = ++request
  error.value = status.value = ''
  busy.value = action
  try {
    if (action === 'preview') {
      const result = await api<Preview>('/storage/preview', { kinds: kinds.value, days: days.value })
      if (id === request) preview.value = result
      return
    }
    if (action === 'clean') {
      const result = await api<Cleaned>(
        '/storage/clean',
        { token: preview.value?.token, confirm: true },
        false,
      )
      if (id !== request) return
      preview.value = undefined
      status.value =
        '已清理 ' +
        result.items +
        ' 组缓存，共 ' +
        bytes(result.bytes) +
        (result.skipped ? '，另有 ' + result.skipped + ' 组未完整清理。' : '。')
    }
    const data = await api<StorageInfo>('/storage')
    if (id === request) info.value = data
  } catch (e) {
    if (id !== request) return
    preview.value = undefined
    error.value = errorMessage(e)
  } finally {
    if (id === request) busy.value = undefined
  }
}
watch(
  enabled,
  (on) => {
    ++request
    preview.value = info.value = undefined
    if (on) void perform('scan')
  },
  { immediate: true },
)
async function copy(path: string) {
  try {
    await navigator.clipboard.writeText(path)
    copied.value = path
  } catch {
    status.value = '请手动选择下方目录并复制。'
  }
}
</script>

<template>
  <WorkflowStorage />
  <p v-if="!enabled">请连接支持存储管理的本机引擎。</p>
  <section v-else class="storage" aria-label="存储空间" :aria-busy="!!busy">
    <header>
      <strong>已统计 {{ info ? bytes(total) : '…' }}</strong>
      <span v-if="info">服务所在磁盘可用 {{ bytes(info.volume.free) }}</span>
      <button aria-label="刷新存储空间" title="重新统计" :disabled="!!busy" @click="perform('scan')">
        <RefreshCw :size="15" />
        刷新
      </button>
    </header>
    <p v-if="busy" role="status">
      {{
        busy === 'scan'
          ? '正在统计本机缓存与任务目录…'
          : busy === 'preview'
            ? '正在校验可清理的编码缓存…'
            : '正在清理并刷新…'
      }}
    </p>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <p v-if="status" class="done" role="status">{{ status }}</p>
    <template v-if="info">
      <div v-if="total" class="distribution" aria-label="文件大小分布">
        <div v-for="row in rows" :key="row.key" class="usage">
          <span>{{ row.title }}</span>
          <span class="track"><i :style="{ width: (row.bytes / total) * 100 + '%' }" /></span>
          <span>{{ row.files }} 个文件</span>
          <b>{{ bytes(row.bytes) }}</b>
        </div>
      </div>
      <p v-else>默认缓存和已登记的任务目录中暂无文件。</p>
      <p>
        仅统计默认缓存与本服务的任务输出，按文件大小合计。自定义共享缓存目录不计入。
        <span v-if="info.skipped || info.limited" class="notice">
          跳过 {{ info.skipped }} 项{{ info.limited ? '，已达扫描上限' : '' }}，部分占用未统计。
        </span>
      </p>
      <div class="cleaning">
        <strong>共享编码缓存 · {{ bytes(shared) }}</strong>
        <p>可在下次训练时重新生成。模型、任务内缓存、保存点和权重均保留。</p>
        <div class="choices">
          <label v-for="kind in encodings" :key="kind">
            <input type="checkbox" v-model="kinds" :value="kind" :disabled="!!busy" />
            {{ groups[kind] }}
          </label>
        </div>
        <div class="choices">
          <ParamSelect
            aria-label="缓存修改时间"
            :value="String(days)"
            :disabled="!!busy"
            @change="days = Number(($event.target as HTMLSelectElement).value)"
          >
            <option v-for="age in ages" :key="age" :value="String(age)">
              {{ age ? age + ' 天前修改的缓存' : '不限修改时间' }}
            </option>
          </ParamSelect>
          <button
            class="outline"
            :disabled="!!busy || !!info.active || !kinds.length || !shared"
            @click="perform('preview')"
          >
            预览清理
          </button>
        </div>
        <p v-if="info.active" class="notice">当前有 {{ info.active }} 个训练或排队任务。空闲后请刷新。</p>
      </div>
      <details v-if="info.runs.length">
        <summary>按占用查看任务目录（{{ info.runs.length }}）</summary>
        <div v-for="row in info.runs.slice(0, visible)" :key="row.id" class="run-location">
          <strong>{{ row.name }}</strong>
          <span>{{ bytes(row.bytes) }} · 其中缓存 {{ bytes(row.private_bytes) }}</span>
          <span class="path">{{ row.directory }}</span>
          <button :aria-label="'复制目录 ' + row.name" @click="copy(row.directory)">
            <Copy :size="14" />
            {{ copied === row.directory ? '已复制' : '复制目录' }}
          </button>
        </div>
        <button v-if="info.runs.length > visible" @click="visible += 20">查看更多</button>
      </details>
    </template>
    <Teleport to="body" v-if="preview">
      <Modal class="clean-dialog" title="清理预览" :close-locked="!!busy" @close="preview = undefined">
        <strong>
          {{
            preview.items
              ? '可清理 ' + bytes(preview.bytes) + ' · ' + preview.items + ' 组缓存'
              : '没有符合条件的缓存'
          }}
        </strong>
        <p>{{ chosen }}，{{ days ? '仅包含 ' + days + ' 天前修改的文件。' : '不限修改时间。' }}</p>
        <p v-if="preview.skipped">已排除 {{ preview.skipped }} 组未通过校验的文件。</p>
        <p v-if="preview.limited">本次达到分批处理上限，清理后可再次预览。</p>
        <p v-if="preview.token">
          确认后将直接删除上述共享编码文件和对应索引，无法撤销。下次训练可能需要重新编码。预览在
          {{ preview.ttl / 60 }} 分钟内有效。
        </p>
        <template #footer>
          <button class="outline" autofocus :disabled="!!busy" @click="preview = undefined">
            {{ preview.token ? '取消' : '返回' }}
          </button>
          <button
            v-if="preview.token"
            class="outline remove-cache"
            :disabled="!!busy"
            @click="perform('clean')"
          >
            <Trash2 :size="14" />
            {{ busy ? '清理中…' : '确认清理' }}
          </button>
        </template>
      </Modal>
    </Teleport>
  </section>
</template>
<style scoped>
.storage {
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.storage header,
.choices,
.choices label {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.storage header strong {
  font-size: 15px;
  margin-right: auto;
}
.storage header span,
.usage {
  color: var(--muted);
  font-size: 12px;
}
.storage button,
.storage summary,
.done {
  color: var(--a);
}
.storage .notice {
  color: var(--warn);
}
.storage .usage {
  display: grid;
  grid-template-columns: 68px 1fr auto 94px;
  gap: 10px;
  align-items: center;
  padding: 4px 0;
}
.usage b {
  text-align: right;
  color: var(--fg);
  font-size: 13px;
}
.track {
  background: var(--raised);
  height: 8px;
  overflow: hidden;
  border-radius: 4px;
}
.track i {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: var(--a);
}
.storage .cleaning {
  background: var(--panel);
  border-radius: var(--radius-menu);
  padding: 16px;
  margin: 16px 0;
}
.choices {
  gap: 8px 16px;
}
.choices + .choices {
  margin-top: 10px;
}
.choices label {
  gap: 4px;
  cursor: pointer;
}
.choices input {
  margin: 0;
  accent-color: var(--a);
}
.choices select {
  height: 34px;
  padding: 4px 9px;
}
.choices button {
  margin-left: auto;
  background: var(--surface);
}
summary {
  cursor: pointer;
  padding: 6px 0;
}
.run-location {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 4px 12px;
  overflow-wrap: anywhere;
  padding: 8px 0;
  border-top: 1px solid var(--line);
}
.run-location span {
  font-size: 12px;
  color: var(--muted);
}
.path {
  user-select: text;
}
.run-location button {
  justify-self: end;
}
.clean-dialog {
  width: min(460px, 92vw);
}
.remove-cache {
  color: var(--error);
  border-color: currentColor;
}
.remove-cache:enabled:hover {
  color: var(--error);
}
@media (max-width: 520px) {
  .usage .track {
    display: none;
  }
  .storage .usage {
    grid-template-columns: 1fr auto auto;
    gap: 6px;
  }
  .run-location {
    display: flex;
    flex-wrap: wrap;
  }
  .choices button {
    margin-left: 0;
  }
}
</style>
