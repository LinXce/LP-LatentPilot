<script setup lang="ts">
import { ref, onMounted, nextTick } from 'vue'
import { frame, isDesktop } from '../desktop'
import { exportDiagnostics } from '../diagnostics'
import { Download, Power, FolderPlus, RefreshCw, Folder } from '@lucide/vue'
import { api, online, connecting, reconnect, roots, snapshot, reason, updateRoots } from '../client'
import { roles } from '../flow/resources'
import AuthorizedRoots from './AuthorizedRoots.vue'
import { type Run, type History, statuses } from '../run/protocol'
import { panel, refresh } from '../run/state'
const emit = defineEmits<{ close: []; confirm: [active: boolean] }>()
const cancelButton = ref<HTMLButtonElement>()
const exitButton = ref<HTMLButtonElement>()
const previewing = ref(false)
const role = ref('models'),
  busy = ref<'grant' | 'diagnostics' | null>(null),
  err = ref(''),
  list = ref<Run[]>(),
  stopping = ref<'sending' | 'accepted' | null>(null)
async function grant() {
  busy.value = 'grant'
  err.value = ''
  try {
    await api('/resources/pick', { role: role.value })
    await updateRoots()
  } catch (e) {
    err.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = null
  }
}
async function diagnostics() {
  busy.value = 'diagnostics'
  err.value = ''
  try {
    if (online.value) await updateRoots()
    await exportDiagnostics()
  } catch (e) {
    err.value = String(e)
  } finally {
    busy.value = null
  }
}
async function preview() {
  if (isDesktop) {
    frame('window-close')
    return
  }
  if (previewing.value) return
  previewing.value = true
  try {
    const data = await api<History>('/runs?active=true&limit=100')
    if (data.total > data.runs.length) throw Error('队列超过 100 项，请先在任务面板中处理排队项')
    list.value = data.runs
    err.value = ''
    emit('confirm', true)
    await nextTick()
    cancelButton.value?.focus()
  } catch (e) {
    err.value = e instanceof Error ? e.message : String(e)
  } finally {
    previewing.value = false
  }
}
async function shutdown() {
  if (!list.value || stopping.value) return
  try {
    stopping.value = 'sending'
    err.value = ''
    await api('/service/shutdown', { ids: list.value.map((r) => r.id), confirm: true }, false)
    stopping.value = 'accepted'
    panel.value = true
    await refresh(true)
    online.value = false
    reason.value = '正在等待服务退出'
  } catch (e) {
    err.value = e instanceof Error ? e.message : String(e)
    stopping.value = null
    list.value = undefined
    emit('confirm', false)
    await nextTick()
    exitButton.value?.focus()
  }
}
onMounted(() => {
  if (online.value) updateRoots().catch((e) => (err.value = String(e)))
})
</script>
<template>
  <div class="service-settings">
    <template v-if="!list">
      <div class="flex-row service-status">
        <strong>
          {{ online ? '已连接 LP-Trainer ' + snapshot.capabilities.engine_version : '离线编辑' }}
        </strong>
        <div class="grow" />
        <button class="outline" :disabled="connecting || !!busy || previewing" @click="reconnect">
          <RefreshCw :size="14" />
          重新连接
        </button>
      </div>
      <p v-if="!online">{{ reason }}</p>
      <template v-else>
        <p>工作流只记录资源引用。为每种用途单独绑定本机目录，导入的文件不会自动取得本机授权。</p>
        <AuthorizedRoots :items="roots" :key="roots.length" settings v-slot="{ item: r }">
          <div class="grant" :class="{ error: !r.available }">
            <Folder :size="15" />
            <span>{{ roles[r.role] }}</span>
            <span>{{ r.path }} {{ r.available ? '' : ' · 已丢失' }}</span>
          </div>
        </AuthorizedRoots>
        <div v-if="snapshot.capabilities.picker" class="flex-row bind">
          <select aria-label="目录用途" v-model="role">
            <option v-for="(name, value) in roles" :key="value" :value="value">{{ name }}</option>
          </select>
          <button class="outline" @click="grant" :disabled="!!busy || previewing || connecting">
            <FolderPlus :size="15" />
            {{ busy === 'grant' ? '等待选择' : '授权目录' }}
          </button>
        </div>
        <p v-else>系统目录选择器未启用，可通过启动参数指定目录。</p>
      </template>
    </template>
    <template v-else-if="!stopping">
      <p>关闭浏览器标签页不会停止训练。退出服务会影响所有连接它的窗口。</p>
      <p v-if="list.length">
        确认后将暂停出队，正在运行的任务会在安全边界停止并尽量保存，等待核验结束才退出。排队任务留到下次手动继续。
      </p>
      <p v-else>当前没有正在运行或排队的任务。</p>
      <ul v-if="list.length" class="service-jobs" aria-label="受影响的任务">
        <li v-for="r in list" :key="r.id">
          <span>{{ r.name }} · {{ r.id.slice(0, 7) }}</span>
          <span>{{ statuses[r.status] }}</span>
        </li>
      </ul>
    </template>
    <p v-else-if="stopping === 'sending'" role="status">正在请求服务正常退出…</p>
    <p v-else role="status">退出请求已送达。可关闭此窗口，服务会在活动任务结束后退出。</p>
    <p v-if="err" class="error" role="alert">{{ err }}</p>
    <div class="flex-row service-actions">
      <button
        v-if="!list && online && snapshot.capabilities.features.includes('shutdown')"
        ref="exitButton"
        class="danger"
        :disabled="!!busy || previewing || connecting"
        @click="preview"
      >
        <Power :size="14" />
        {{ isDesktop ? '退出应用和服务' : '退出服务' }}
      </button>
      <div class="grow" />
      <button
        v-if="!list"
        :disabled="!!busy || previewing || connecting"
        title="只包含版本、环境、资源数量和运行摘要，不含本机路径、日志和提示词"
        @click="diagnostics"
      >
        <Download :size="14" />
        {{ busy === 'diagnostics' ? '正在导出' : '导出诊断' }}
      </button>
      <button v-if="list" ref="cancelButton" class="outline" @click="emit('close')">
        {{ !stopping ? '取消' : '关闭' }}
      </button>
      <button v-if="list && !stopping" class="danger" @click="shutdown">
        {{ list.length ? '正常停止并退出服务' : '确认退出服务' }}
      </button>
    </div>
  </div>
</template>
<style scoped>
.service-actions,
.service-status {
  flex-wrap: wrap;
  gap: 6px;
  font-size: 13px;
}
.service-actions {
  border-top: 1px solid var(--line);
  padding-top: 13px;
  margin-top: 21px;
}
.service-status strong {
  overflow-wrap: anywhere;
}
.grant {
  display: grid;
  grid-template-columns: 18px 78px minmax(0, 1fr);
  gap: 7px;
  padding: 9px 0;
  align-items: center;
  border-bottom: 1px solid var(--line);
  font-size: 13px;
  overflow-wrap: anywhere;
}
.grant svg {
  color: var(--warn);
}
.bind {
  flex-wrap: wrap;
  margin: 15px 0 0;
}
.service-jobs {
  max-height: min(26dvh, 180px);
  padding: 0;
  overflow: auto;
  overscroll-behavior: contain;
  font-size: 13px;
}
.service-jobs li {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: 10px;
  border-bottom: 1px solid var(--line);
  padding: 7px;
  overflow-wrap: anywhere;
}
@media (max-width: 480px) {
  .grant {
    grid-template-columns: 18px minmax(0, 1fr);
    gap: 4px;
  }
  .grant span:last-child {
    grid-column: 2;
    font-size: 12px;
  }
  .service-actions {
    font-size: 12px;
  }
}
</style>
