<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { Check, FolderOpen, RotateCw, PackageCheck, LoaderCircle } from '@lucide/vue'
import { isDesktop, onUpdate, requestUpdate, type UpdateRequest } from '../desktop'
import { online, snapshot } from '../client'
import { activeCount, actionPending, lost, reviewingUpdate } from '../run/state'
import { reviewShutdown } from '../run/shutdown'
import { errorMessage } from '../format'
import { readUpdate, type UpdateState } from './updateState'

const version = __CANVAS_VERSION__
const info = shallowRef<UpdateState>()
const source = ref(false)
const pending = ref('')
const warning = ref('')
const confirming = ref(false)
const available = computed(() =>
  info.value?.state === 'available' || info.value?.state === 'ready' ? info.value : undefined,
)
watch(available, (item) => {
  reviewingUpdate.value = item?.state === 'ready' || !!item?.dependencies
})
const blocked = computed(() =>
  activeCount.value
    ? '仍有训练或排队任务，结束后可重启更新。'
    : actionPending.value
      ? '正在提交任务，请稍后重试。'
      : !online.value || lost.value
        ? '请先连接训练服务，确认队列状态。'
        : '',
)
let dispose: (() => void) | undefined
let timeout: ReturnType<typeof setTimeout> | undefined
function wait(label: string, nativeDialog = false) {
  clearTimeout(timeout)
  pending.value = label
  if (!nativeDialog)
    timeout = setTimeout(() => {
      pending.value = ''
      warning.value = '未收到更新程序的响应，请稍后重新打开此页。'
    }, 180000)
}
function send(action: UpdateRequest, label: string) {
  warning.value = ''
  confirming.value = false
  wait(label, action === 'update-local')
  requestUpdate(action)
}
function receive(raw: string) {
  const event = readUpdate(raw)
  clearTimeout(timeout)
  if (event?.state === 'progress') return wait(event.message)
  pending.value = ''
  if (!event || event.state === 'error') {
    warning.value = event?.message || '无法读取版本信息，请重新检查。'
    return
  }
  if (event.state === 'source') source.value = true
  if ('current' in event) {
    info.value = event
    warning.value = event.message || ''
  }
}
async function restart() {
  const candidate = available.value
  if (candidate?.state !== 'ready' || blocked.value || pending.value) return
  warning.value = ''
  wait('核对本机任务队列…')
  try {
    const queue = await reviewShutdown()
    if (queue.operation) throw Error('正在' + queue.operation.name + '，请在结束后再重启。')
    if (queue.jobs.length || blocked.value) throw Error('队列已变化，任务结束后再重启。')
    if (!dispose) return
    send(`update-restart:${candidate.token}`, '核验更新并保存草稿…')
  } catch (error) {
    clearTimeout(timeout)
    pending.value = ''
    warning.value = errorMessage(error)
  }
}
function prepare() {
  const candidate = available.value
  if (!candidate || candidate.state !== 'available') return
  send(`update-stage:${candidate.token}`, '准备并校验更新…')
}
function selectPackage() {
  send('update-local', '选择本地文件…')
}
onMounted(() => {
  if (!isDesktop) return
  dispose = onUpdate(receive)
  send('update-status', '读取安装信息…')
})
onUnmounted(() => {
  reviewingUpdate.value = false
  clearTimeout(timeout)
  dispose?.()
  dispose = undefined
})
</script>
<template>
  <section class="software-update" aria-label="软件更新">
    <header>
      <img src="/mark.svg" alt="" width="42" height="42" />
      <div>
        <h2>LP-LatentPilot</h2>
        <span class="version" v-if="info">
          当前安装 r{{ info.current.revision }}
          <template v-if="info.state === 'current'">· 与所选更新包版本相同</template>
        </span>
      </div>
    </header>
    <dl>
      <div>
        <dt>训练引擎</dt>
        <dd>
          {{ info?.current.trainer || (online ? snapshot.capabilities.engine_version : '未连接') }}
          <strong v-if="available && available.release.trainer !== info?.current.trainer">
            → {{ available.release.trainer }}
          </strong>
        </dd>
      </div>
      <div>
        <dt>训练画布</dt>
        <dd>
          {{ info?.current.canvas || version }}
          <strong v-if="available && available.release.canvas !== info?.current.canvas">
            → {{ available.release.canvas }}
          </strong>
        </dd>
      </div>
    </dl>
    <p v-if="!isDesktop">请在 LP-LatentPilot 桌面应用的「设置 → 软件更新」中检查版本。</p>
    <p v-else-if="source">当前为源码工作区，已保护本地修改。使用独立安装版可在这里更新软件。</p>
    <div v-if="available" class="release">
      <h3>
        <Check v-if="available.state === 'ready'" :size="17" />
        <PackageCheck v-else :size="17" />
        {{ available.state === 'ready' ? '更新已就绪' : '可用更新' }} · r{{ available.release.revision }}
        <span>{{ (available.bytes / 1048576).toFixed(1) }} MiB</span>
      </h3>
      <p v-if="available.notes" class="notes">{{ available.notes }}</p>
      <p v-if="available.dependencies">
        {{
          available.state === 'ready'
            ? '新训练环境已通过校验。'
            : '本次需联网下载训练依赖，可能需要数 GB。优先使用镜像，失败时回退官方源。原环境会保留到更新完成。'
        }}
      </p>
      <p v-else>复用已安装的 Python 和训练依赖，保留工作流、模型和训练记录。</p>
      <p v-if="available.state === 'ready' || (available.dependencies && blocked)" class="reminder">
        {{ blocked || '重启会保存当前草稿、关闭本机服务并自动重新打开训练器。' }}
      </p>
      <div class="actions">
        <button
          v-if="available.state === 'available'"
          class="primary"
          :disabled="!!pending || (available.dependencies && !!blocked)"
          @click="prepare"
        >
          <PackageCheck :size="15" />
          {{ available.dependencies ? '下载并准备新环境' : '准备更新' }}
        </button>
        <button
          v-else-if="!confirming"
          class="primary"
          :disabled="!!pending || !!blocked"
          @click="confirming = true"
        >
          <RotateCw :size="15" />
          安装并重启
        </button>
        <template v-else>
          <button class="primary" :disabled="!!blocked || !!pending" @click="restart">确认重启</button>
          <button class="outline" @click="confirming = false">稍后再说</button>
        </template>
      </div>
    </div>
    <div role="status" aria-live="polite">
      <p v-if="pending" class="working">
        <LoaderCircle :size="16" />
        {{ pending }}
      </p>
      <p v-if="warning" class="error">{{ warning }}</p>
    </div>
    <footer v-if="info && !confirming">
      <div>
        <strong>本地更新</strong>
        <p>选择可信的程序更新 ZIP，无需解压。更新前会核对版本和文件。</p>
      </div>
      <button :class="available ? 'outline' : 'primary'" :disabled="!!pending" @click="selectPackage">
        <FolderOpen :size="15" />
        选择更新包
      </button>
    </footer>
  </section>
</template>
<style scoped>
.software-update {
  font-size: 13px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}
header,
footer,
h3,
.actions,
.working {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
}
header > div,
footer > div {
  flex: 1 1 180px;
}
h2,
h3,
p {
  margin: 0;
}
h2 {
  font-size: 18px;
}
h3 {
  font-size: 15px;
  gap: 7px;
  margin-bottom: 8px;
}
h3 span,
.version,
p {
  color: var(--muted);
  font-weight: normal;
}
h3 span {
  margin-left: auto;
  font-size: 13px;
}
dl {
  margin: 18px 0;
}
dl div {
  display: grid;
  grid-template-columns: minmax(84px, 20%) 1fr;
  align-items: baseline;
  border-top: 1px solid var(--line);
  padding: 10px 0;
}
dt {
  color: var(--muted);
}
dd {
  margin: 0;
  font-variant-numeric: tabular-nums;
}
dd strong,
.working {
  color: var(--a);
}
.release {
  padding: 18px;
  background: var(--tint-bg);
  border: 1px solid var(--accent-line);
  margin-bottom: 16px;
}
.notes {
  white-space: pre-line;
  margin-bottom: 12px;
  color: var(--fg);
}
.reminder {
  margin-top: 6px;
  color: var(--fg);
}
.actions,
footer {
  margin-top: 16px;
}
footer {
  border-top: 1px solid var(--line);
  padding-top: 18px;
}
.error {
  color: var(--error);
}
@media (prefers-reduced-motion: no-preference) {
  .working :deep(svg) {
    animation: rotate 1s linear infinite;
  }
}
@keyframes rotate {
  to {
    transform: rotate(360deg);
  }
}
</style>
