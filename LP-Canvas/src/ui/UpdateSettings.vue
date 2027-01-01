<script setup lang="ts">
import { tx, uiLocale } from '../i18n/core.ts'
import { engineMessage } from '../i18n/engine.ts'
import { computed, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { Check, FolderOpen, RotateCw, PackageCheck, LoaderCircle } from '@lucide/vue'
import { isDesktop, onUpdate, requestUpdate, type UpdateRequest } from '../desktop'
import { online, snapshot } from '../client'
import { activeCount, actionPending, lost, reviewingUpdate } from '../run/state'
import { reviewShutdown } from '../run/shutdown'
import { errorMessage } from '../format'
import { readUpdate, updateNotes, type UpdateMessage, type UpdateState } from './updateState'

const version = __CANVAS_VERSION__
const info = shallowRef<UpdateState>()
const source = ref(false)
// Keep native text pairs or a local label resolver alive across language changes.
type Label = UpdateMessage | (() => string)
const pending = shallowRef<Label>()
const warning = shallowRef<Label>()
const useEnglish = computed(() => uiLocale() === 'en-US')
const confirming = ref(false)
const available = computed(() =>
  info.value?.state === 'available' || info.value?.state === 'ready' ? info.value : undefined,
)
const notes = computed(() => (available.value ? updateNotes(available.value, useEnglish.value) : ''))
function displayMessage(label: Label) {
  if (typeof label === 'function') return label()
  const { message, message_en } = label
  return useEnglish.value && message_en ? message_en : engineMessage(message)
}
watch(available, (item) => {
  reviewingUpdate.value = item?.state === 'ready' || !!item?.dependencies
})
const blocked = computed(() =>
  activeCount.value
    ? tx('仍有训练或排队任务，结束后可重启更新。')
    : actionPending.value
      ? tx('正在提交任务，请稍后重试。')
      : !online.value || lost.value
        ? tx('请先连接训练服务，确认队列状态。')
        : '',
)
let dispose: (() => void) | undefined
let timeout: ReturnType<typeof setTimeout> | undefined
function wait(label: Label, nativeDialog = false) {
  clearTimeout(timeout)
  pending.value = label
  warning.value = undefined
  if (!nativeDialog)
    timeout = setTimeout(() => {
      pending.value = undefined
      warning.value = () => tx('未收到更新程序的响应，请稍后重新打开此页。')
    }, 180000)
}
function send(action: UpdateRequest, label: () => string) {
  confirming.value = false
  wait(label, action === 'update-local')
  requestUpdate(action)
}
function receive(raw: string) {
  const event = readUpdate(raw)
  clearTimeout(timeout)
  if (event?.state === 'progress') {
    wait(event)
    return
  }
  pending.value = undefined
  if (!event || event.state === 'error') {
    warning.value = event?.message ? event : () => tx('无法读取版本信息，请重新检查。')
    return
  }
  if (event.state === 'source') source.value = true
  if ('current' in event) {
    info.value = event
    warning.value = event.message ? { message: event.message, message_en: event.message_en } : undefined
  }
}
async function restart() {
  const candidate = available.value
  if (candidate?.state !== 'ready' || blocked.value || pending.value) return
  wait(() => tx('核对本机任务队列…'))
  try {
    const queue = await reviewShutdown()
    if (!dispose) return
    const operation = queue.operation
    if (operation || queue.jobs.length || blocked.value) {
      clearTimeout(timeout)
      pending.value = undefined
      warning.value = operation
        ? () => tx('正在{0}，请在结束后再重启。', tx(operation.name))
        : () => tx('队列已变化，任务结束后再重启。')
      return
    }
    send(`update-restart:${candidate.token}`, () => tx('核验更新并保存草稿…'))
  } catch (error) {
    clearTimeout(timeout)
    pending.value = undefined
    warning.value = { message: errorMessage(error) }
  }
}
function prepare() {
  const candidate = available.value
  if (!candidate || candidate.state !== 'available') return
  send(`update-stage:${candidate.token}`, () => tx('准备并校验更新…'))
}
function selectPackage() {
  send('update-local', () => tx('选择本地文件…'))
}
onMounted(() => {
  if (!isDesktop) return
  dispose = onUpdate(receive)
  send('update-status', () => tx('读取安装信息…'))
})
onUnmounted(() => {
  reviewingUpdate.value = false
  clearTimeout(timeout)
  dispose?.()
  dispose = undefined
})
</script>
<template>
  <section class="software-update" :aria-label="tx('软件更新')">
    <header>
      <img src="/mark.svg" alt="" width="42" height="42" />
      <div>
        <h2>LP-LatentPilot</h2>
        <span class="version" v-if="info">
          {{ tx('当前安装 r{0}', info.current.revision) }}
          <template v-if="info.state === 'current'">{{ tx('· 与所选更新包版本相同') }}</template>
        </span>
      </div>
    </header>
    <dl>
      <div>
        <dt>{{ tx('训练引擎') }}</dt>
        <dd>
          {{ info?.current.trainer || (online ? snapshot.capabilities.engine_version : tx('未连接')) }}
          <strong v-if="available && available.release.trainer !== info?.current.trainer">
            → {{ available.release.trainer }}
          </strong>
        </dd>
      </div>
      <div>
        <dt>{{ tx('训练画布') }}</dt>
        <dd>
          {{ info?.current.canvas || version }}
          <strong v-if="available && available.release.canvas !== info?.current.canvas">
            → {{ available.release.canvas }}
          </strong>
        </dd>
      </div>
    </dl>
    <p v-if="!isDesktop">{{ tx('请在 LP-LatentPilot 桌面应用的「设置 → 软件更新」中检查版本。') }}</p>
    <p v-else-if="source">{{ tx('当前为源码工作区，已保护本地修改。使用独立安装版可在这里更新软件。') }}</p>
    <div v-if="available" class="release">
      <h3>
        <Check v-if="available.state === 'ready'" :size="17" />
        <PackageCheck v-else :size="17" />
        {{ available.state === 'ready' ? tx('更新已就绪') : tx('可用更新') }} · r{{
          available.release.revision
        }}
        <span>{{ (available.bytes / 1048576).toFixed(1) }} MiB</span>
      </h3>
      <p v-if="notes" class="notes">{{ notes }}</p>
      <p v-if="available.dependencies">
        {{
          available.state === 'ready'
            ? tx('新训练环境已通过校验。')
            : tx(
                '本次需联网下载训练依赖，可能需要数 GB。优先使用镜像，失败时回退官方源。原环境会保留到更新完成。',
              )
        }}
      </p>
      <p v-else>{{ tx('复用已安装的 Python 和训练依赖，保留工作流、模型和训练记录。') }}</p>
      <p v-if="available.state === 'ready' || (available.dependencies && blocked)" class="reminder">
        {{ blocked || tx('重启会保存当前草稿、关闭本机服务并自动重新打开训练器。') }}
      </p>
      <div class="actions">
        <button
          v-if="available.state === 'available'"
          class="primary"
          :disabled="!!pending || (available.dependencies && !!blocked)"
          @click="prepare"
        >
          <PackageCheck :size="15" />
          {{ available.dependencies ? tx('下载并准备新环境') : tx('准备更新') }}
        </button>
        <button
          v-else-if="!confirming"
          class="primary"
          :disabled="!!pending || !!blocked"
          @click="confirming = true"
        >
          <RotateCw :size="15" />
          {{ tx('安装并重启') }}
        </button>
        <template v-else>
          <button class="primary" :disabled="!!blocked || !!pending" @click="restart">
            {{ tx('确认重启') }}
          </button>
          <button class="outline" @click="confirming = false">{{ tx('稍后再说') }}</button>
        </template>
      </div>
    </div>
    <div role="status" aria-live="polite">
      <p v-if="pending" class="working">
        <LoaderCircle :size="16" />
        {{ displayMessage(pending) }}
      </p>
      <p v-if="warning" class="error">{{ displayMessage(warning) }}</p>
    </div>
    <footer v-if="info && !confirming">
      <div>
        <strong>{{ tx('本地更新') }}</strong>
        <p>{{ tx('选择可信的程序更新 ZIP，无需解压。更新前会核对版本和文件。') }}</p>
      </div>
      <button :class="available ? 'outline' : 'primary'" :disabled="!!pending" @click="selectPackage">
        <FolderOpen :size="15" />
        {{ tx('选择更新包') }}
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
