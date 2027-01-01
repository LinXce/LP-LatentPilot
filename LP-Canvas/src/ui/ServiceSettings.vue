<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { exportDiagnostics } from '../diagnostics'
import { Download, Power, FolderPlus, RefreshCw, Folder } from '@lucide/vue'
import Modal from './Modal.vue'
import { api, online, connecting, reconnect, roots, snapshot, reason, updateRoots } from '../client'
import { roles } from '../flow/resources'
import { type Run, type History, statuses } from '../run/protocol'
import { panel, refresh } from '../run/state'
const emit = defineEmits<{ close: [] }>()
const role = ref('models'),
  busy = ref(false),
  err = ref(''),
  list = ref<Run[]>(),
  stopping = ref(false)
async function grant() {
  busy.value = true
  err.value = ''
  try {
    await api('/resources/pick', { role: role.value })
    await updateRoots()
  } catch (e) {
    err.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}
async function diagnostics() {
  busy.value = true
  err.value = ''
  try {
    if (online.value) await updateRoots()
    await exportDiagnostics()
  } catch (e) {
    err.value = String(e)
  } finally {
    busy.value = false
  }
}
async function preview() {
  try {
    const data = await api<History>('/runs?active=true&limit=100')
    if (data.total > data.runs.length) throw Error('队列超过 100 项，请先在任务面板中处理排队项')
    list.value = data.runs
    err.value = ''
  } catch (e) {
    err.value = e instanceof Error ? e.message : String(e)
  }
}
async function shutdown() {
  if (!list.value || stopping.value) return
  try {
    stopping.value = true
    err.value = ''
    await api('/service/shutdown', { ids: list.value.map((r) => r.id), confirm: true }, false)
    panel.value = true
    await refresh(true)
    online.value = false
    reason.value = '正在等待服务退出'
  } catch (e) {
    err.value = e instanceof Error ? e.message : String(e)
    stopping.value = false
    list.value = undefined
  }
}
onMounted(() => {
  if (online.value) updateRoots().catch((e) => (err.value = String(e)))
})
</script>
<template>
  <Modal :title="list ? '退出本机训练服务' : '本机资源与服务'" @close="emit('close')">
    <template v-if="!list">
      <div class="flex-row">
        <strong>
          {{ online ? '已连接 LP-Trainer ' + snapshot.capabilities.engine_version : '离线编辑' }}
        </strong>
        <div class="grow" />
        <button class="outline" :disabled="connecting" @click="reconnect">
          <RefreshCw :size="14" />
          重新连接
        </button>
      </div>
      <p v-if="!online">{{ reason }}</p>
      <template v-else>
        <p>工作流只记录资源引用。为每种用途单独绑定本机目录，导入的文件不会自动取得本机授权。</p>
        <div v-for="r in roots" :key="r.id" class="grant" :class="{ error: !r.available }">
          <Folder :size="15" />
          <span>{{ roles[r.role] }}</span>
          <span>{{ r.path }} {{ r.available ? '' : ' · 已丢失' }}</span>
        </div>
        <div v-if="snapshot.capabilities.picker" class="flex-row bind">
          <select aria-label="目录用途" v-model="role">
            <option v-for="(name, value) in roles" :key="value" :value="value">{{ name }}</option>
          </select>
          <button class="outline" @click="grant" :disabled="busy">
            <FolderPlus :size="15" />
            {{ busy ? '等待选择' : '授权目录' }}
          </button>
        </div>
        <p v-else>系统目录选择器未启用，可通过启动参数指定目录。</p>
      </template>
    </template>
    <template v-else-if="!stopping">
      <p>关闭浏览器不会停止训练。退出服务会影响所有连接它的窗口。</p>
      <p v-if="list.length">
        确认后将暂停出队，正在运行的任务会在安全边界停止并尽量保存，等待核验结束才退出。排队任务留到下次手动继续。
      </p>
      <p v-else>当前没有正在运行或排队的任务。</p>
      <div v-for="r in list" :key="r.id" class="flex-row">
        <span>{{ r.name }} · {{ r.id.slice(0, 7) }}</span>
        <div class="grow" />
        {{ statuses[r.status] }}
      </div>
    </template>
    <p v-else>退出请求已送达。可关闭此窗口，服务会在活动任务结束后退出。</p>
    <p v-if="err" class="error">{{ err }}</p>
    <template #footer>
      <button
        v-if="!list && online && snapshot.capabilities.features.includes('shutdown')"
        class="danger"
        @click="preview"
      >
        <Power :size="14" />
        退出服务
      </button>
      <div class="grow" />
      <button
        v-if="!list"
        :disabled="busy"
        title="只包含版本、环境、资源数量和运行摘要，不含本机路径、日志和提示词"
        @click="diagnostics"
      >
        <Download :size="14" />
        导出诊断
      </button>
      <button class="outline" @click="emit('close')">{{ list && !stopping ? '取消' : '关闭' }}</button>
      <button v-if="list && !stopping" class="danger" @click="shutdown">
        {{ list.length ? '正常停止并退出服务' : '确认退出服务' }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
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
  margin: 15px 0 0;
}
</style>
