<script setup lang="ts">
import { tx, closeLabel } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { computed, ref, shallowRef, onMounted, nextTick } from 'vue'
import { frame, isDesktop } from '../desktop'
import { exportDiagnostics, environmentReport, type EnvironmentReport } from '../diagnostics'
import { FileOutput, Power, FolderPlus, RefreshCw, Folder, Stethoscope } from '@lucide/vue'
import { api, online, connecting, reconnect, roots, snapshot, reason, updateRoots } from '../client'
import { roles } from '../flow/resources'
import AuthorizedRoots from './AuthorizedRoots.vue'
import { statuses } from '../run/protocol'
import { reviewShutdown } from '../run/shutdown'
import { panel } from '../run/state'
import { refresh } from '../run/monitor'
import CompletionSettings from './CompletionSettings.vue'
const emit = defineEmits<{ close: []; confirm: [active: boolean] }>()
const cancelButton = ref<HTMLButtonElement>()
const exitButton = ref<HTMLButtonElement>()
const previewing = ref(false)
const role = ref('models'),
  busy = ref<'grant' | 'diagnostics' | 'environment' | null>(null),
  environment = shallowRef<EnvironmentReport>(),
  err = ref(''),
  review = shallowRef<Awaited<ReturnType<typeof reviewShutdown>>>(),
  list = computed(() => review.value?.jobs),
  stopping = ref<'sending' | 'accepted' | null>(null)
function refreshConnection() {
  environment.value = undefined
  return reconnect()
}
async function inspectEnvironment() {
  if (environment.value) {
    environment.value = undefined
    return
  }
  busy.value = 'environment'
  err.value = ''
  try {
    environment.value = await environmentReport()
  } catch (e) {
    err.value = errorMessage(e)
  } finally {
    busy.value = null
  }
}
async function grant() {
  busy.value = 'grant'
  err.value = ''
  try {
    await api('/resources/pick', { role: role.value })
    await updateRoots()
  } catch (e) {
    err.value = errorMessage(e)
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
    review.value = await reviewShutdown()
    err.value = ''
    emit('confirm', true)
    await nextTick()
    cancelButton.value?.focus()
  } catch (e) {
    err.value = errorMessage(e)
  } finally {
    previewing.value = false
  }
}
async function shutdown() {
  if (!review.value || stopping.value) return
  try {
    stopping.value = 'sending'
    err.value = ''
    await review.value.stop()
    stopping.value = 'accepted'
    panel.value = true
    await refresh(true)
    online.value = false
    reason.value = tx('正在等待服务退出')
  } catch (e) {
    err.value = errorMessage(e)
    stopping.value = null
    review.value = undefined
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
          {{ online ? tx('已连接 LP-Trainer {0}', snapshot.capabilities.engine_version) : tx('离线编辑') }}
        </strong>
        <div class="grow" />
        <button
          v-if="online && snapshot.capabilities.features.includes('diagnostics')"
          class="outline"
          :disabled="!!busy || connecting || previewing"
          :aria-expanded="!!environment"
          @click="inspectEnvironment"
        >
          <Stethoscope :size="14" />
          {{ busy === 'environment' ? tx('检查中…') : environment ? tx('收起检查') : tx('环境检查') }}
        </button>
        <button class="outline" :disabled="connecting || !!busy || previewing" @click="refreshConnection">
          <RefreshCw :size="14" />
          {{ tx('重新连接') }}
        </button>
      </div>
      <p v-if="!online">{{ tx(reason) }}</p>
      <template v-else>
        <CompletionSettings v-if="snapshot.capabilities.features.includes('run_notifications')" />
        <section v-if="environment" :aria-label="tx('本机运行环境')" class="environment">
          <strong>
            Python {{ environment.python }} · PyTorch {{ environment.dependencies?.torch || tx('未安装') }}
          </strong>
          <span v-if="environment.lock">
            {{
              tx(
                '{0} · 固定依赖匹配 {1} / {2}',
                environment.lock.managed ? tx('独立环境') : tx('本地环境'),
                environment.lock.count - environment.lock.differences.length,
                environment.lock.count,
              )
            }}
          </span>
          <span v-else>{{ tx('此服务未提供固定依赖清单。') }}</span>
          <span v-if="environment.lock?.lock_changed" class="error">
            {{ tx('依赖清单已更新，建议重新核验安装。') }}
          </span>
          <span v-for="diff in environment.lock?.differences" :key="diff.package">
            {{ tx('{0} · 当前 {1} · 需要 {2}', diff.package, diff.version || tx('未安装'), diff.expected) }}
          </span>
          <span v-for="message in environment.errors" :key="message" class="error">{{ message }}</span>
          <span v-for="message in environment.warnings" :key="message">{{ message }}</span>
          <small>
            {{
              tx(
                '这里只读取版本信息。需要校验文件或检测 CUDA 时，请先正常退出训练器，按住 Shift 双击启动器。',
              )
            }}
          </small>
        </section>
        <p>
          {{ tx('工作流只记录资源引用。为每种用途单独绑定本机目录，导入的文件不会自动取得本机授权。') }}
        </p>
        <AuthorizedRoots :items="roots" :key="roots.length" settings v-slot="{ item: r }">
          <div class="grant" :class="{ error: !r.available }">
            <Folder :size="15" />
            <span>{{ roles[r.role] }}</span>
            <span>{{ r.path }} {{ r.available ? '' : tx(' · 已丢失') }}</span>
          </div>
        </AuthorizedRoots>
        <div v-if="snapshot.capabilities.picker" class="flex-row bind">
          <select :aria-label="tx('目录用途')" v-model="role">
            <option v-for="(name, value) in roles" :key="value" :value="value">{{ name }}</option>
          </select>
          <button class="outline" @click="grant" :disabled="!!busy || previewing || connecting">
            <FolderPlus :size="15" />
            {{ busy === 'grant' ? tx('等待选择') : tx('授权目录') }}
          </button>
        </div>
        <p v-else>{{ tx('系统目录选择器未启用，可通过启动参数指定目录。') }}</p>
      </template>
    </template>
    <template v-else-if="!stopping">
      <p>{{ tx('关闭浏览器标签页不会停止训练。退出服务会影响所有连接它的窗口。') }}</p>
      <p v-if="review?.operation">
        {{ tx('正在{0}。退出会停止当前操作，未完成的进度可能丢失。', tx(review.operation.name)) }}
      </p>
      <p v-else-if="list.length">
        {{
          tx(
            '确认后将暂停出队，正在运行的任务会在安全边界停止并尽量保存，等待核验结束才退出。排队任务留到下次手动继续。',
          )
        }}
      </p>
      <p v-else>{{ tx('当前没有正在运行或排队的任务。') }}</p>
      <ul v-if="list.length" class="service-jobs" :aria-label="tx('受影响的任务')">
        <li v-for="r in list" :key="r.id">
          <span>{{ r.name }} · {{ r.id.slice(0, 7) }}</span>
          <span>{{ statuses[r.status] }}</span>
        </li>
      </ul>
    </template>
    <p v-else-if="stopping === 'sending'" role="status">{{ tx('正在请求服务正常退出…') }}</p>
    <p v-else role="status">{{ tx('退出请求已送达。可关闭此窗口，服务会在活动任务结束后退出。') }}</p>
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
        {{ isDesktop ? tx('退出应用和服务') : tx('退出服务') }}
      </button>
      <div class="grow" />
      <button
        v-if="!list"
        :disabled="!!busy || previewing || connecting"
        :title="tx('只包含版本、环境、资源数量和运行摘要，不含本机路径、日志和提示词')"
        @click="diagnostics"
      >
        <FileOutput :size="14" />
        {{ busy === 'diagnostics' ? tx('正在导出') : tx('导出诊断') }}
      </button>
      <button v-if="list" ref="cancelButton" class="outline" @click="emit('close')">
        {{ !stopping ? tx('取消') : closeLabel() }}
      </button>
      <button v-if="list && !stopping" class="danger" @click="shutdown">
        {{ list.length || review?.operation ? tx('正常停止并退出服务') : tx('确认退出服务') }}
      </button>
    </div>
  </div>
</template>
<style scoped>
.service-actions,
.service-status {
  flex-wrap: wrap;
  gap: 8px;
  font-size: 13px;
}
.service-actions {
  border-top: 1px solid var(--line);
  padding-top: 16px;
  margin-top: 24px;
}
.service-status strong {
  overflow-wrap: anywhere;
}
.environment {
  display: grid;
  gap: 6px;
  margin-top: 12px;
  padding: 12px 14px;
  border: 1px solid var(--line);
  border-left: 3px solid var(--a);
  font-size: 13px;
  overflow-wrap: anywhere;
}
.environment small {
  color: var(--muted);
  font-size: 12px;
}
.grant {
  display: grid;
  grid-template-columns: 18px 78px minmax(0, 1fr);
  gap: 8px;
  padding: 8px 0;
  align-items: center;
  border-bottom: 1px solid var(--line);
  font-size: 13px;
  overflow-wrap: anywhere;
}
.grant svg {
  color: var(--muted);
}
.grant.error svg {
  color: var(--error);
}
.bind {
  flex-wrap: wrap;
  margin: 16px 0 0;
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
  gap: 8px;
  border-bottom: 1px solid var(--line);
  padding: 8px;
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
