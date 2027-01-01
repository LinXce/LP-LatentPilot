<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { computed, ref, watch, onScopeDispose } from 'vue'
import { FolderOpen, FolderSync, Undo2 } from '@lucide/vue'
import { api, online, snapshot } from '../client'

type Location = {
  directory: string
  default: string
  project: boolean
  generation: number
  available: boolean
  count: number
  warning: string
}
type Choice = { token: string; directory: string }
const enabled = computed(
  () => online.value && snapshot.value.capabilities.features.includes('workflow_storage'),
)
const location = ref<Location>()
const next = ref<Choice>()
const message = ref('')
const error = ref('')
const busy = ref<'load' | 'pick' | 'change'>()
let serial = 0
onScopeDispose(() => ++serial)
async function perform(action: NonNullable<typeof busy.value>) {
  const attempt = ++serial
  busy.value = action
  message.value = error.value = ''
  try {
    if (action === 'load') {
      const result = await api<Location>('/workflow-storage')
      if (attempt === serial) location.value = result
    } else if (action === 'pick') {
      const result = await api<Choice | { token: null }>('/workflow-storage/pick', {}, false)
      if (attempt === serial && result.token) next.value = result
    } else {
      const body = { token: next.value?.token, generation: location.value?.generation }
      const result = await api<Location & { moved: number; kept: number; backup: string }>(
        '/workflow-storage/change',
        body,
        false,
      )
      if (attempt !== serial) return
      location.value = result
      next.value = undefined
      message.value = result.moved
        ? tx('已迁移 {0} 份工作流。备份位于 {1}', result.moved, result.backup)
        : tx('已切换工作流目录。')
      if (result.kept)
        message.value += tx('。原目录中有 {0} 份文件发生变更或无法移走，已保留。', result.kept)
    }
  } catch (e) {
    if (attempt !== serial) return
    next.value = undefined
    error.value = errorMessage(e)
  } finally {
    if (attempt === serial) busy.value = undefined
  }
}
function reset() {
  if (!location.value) return
  error.value = message.value = ''
  next.value = { token: 'default', directory: location.value.default }
}
watch(
  enabled,
  (on) => {
    ++serial
    location.value = next.value = undefined
    if (on) void perform('load')
  },
  { immediate: true },
)
</script>

<template>
  <section v-if="enabled" class="workflow-storage" :aria-label="tx('工作流存储')" :aria-busy="!!busy">
    <header>
      <strong>{{ tx('工作流目录') }}</strong>
      <span v-if="location">
        {{
          tx(
            '{0} · {1} 份',
            location.directory === location.default
              ? location.project
                ? tx('项目默认')
                : tx('服务默认')
              : tx('自定义'),
            location.count,
          )
        }}
      </span>
    </header>
    <template v-if="location">
      <div class="path">{{ location.directory }}</div>
      <p v-if="!location.available" class="error">
        {{ tx('目录不可用。请重新连接原目录，或选择包含原工作流的文件夹。') }}
      </p>
      <p v-else-if="location.warning" class="error">{{ location.warning }}</p>
      <template v-if="next">
        <p>{{ tx('将使用以下目录') }}</p>
        <div class="path target">{{ next.directory }}</div>
        <p v-if="location.available">
          {{
            tx(
              '迁移已保存的工作流并备份原文件。同名文件内容不同时会停止。模型、数据集、草稿与训练记录保持原位。',
            )
          }}
        </p>
        <p v-else>{{ tx('核对已有工作流后重新关联，新目录需要包含原文件。') }}</p>
        <div class="actions">
          <button :disabled="!!busy" @click="next = undefined">{{ tx('取消') }}</button>
          <button class="primary" :disabled="!!busy" @click="perform('change')">
            <FolderSync :size="14" />
            {{
              busy
                ? tx('正在校验…')
                : location.available && location.count
                  ? tx('迁移并使用')
                  : tx('使用此目录')
            }}
          </button>
        </div>
      </template>
      <div v-else class="actions">
        <button
          v-if="snapshot.capabilities.picker"
          :disabled="!!busy"
          class="outline"
          @click="perform('pick')"
        >
          <FolderOpen :size="14" />
          {{ busy === 'pick' ? tx('正在选择…') : tx('更改目录') }}
        </button>
        <span v-else>{{ tx('服务已禁用目录选择器') }}</span>
        <button
          v-if="location.directory !== location.default"
          :disabled="!!busy"
          :title="location.default"
          @click="reset"
        >
          <Undo2 :size="14" />
          {{ tx('恢复默认目录') }}
        </button>
      </div>
    </template>
    <p v-if="error" role="alert" class="error">
      {{ error }}
      <button :disabled="!!busy" @click="perform('load')">{{ tx('刷新目录') }}</button>
    </p>
    <p v-if="message" role="status">{{ message }}</p>
  </section>
</template>

<style scoped>
.workflow-storage {
  padding-bottom: 16px;
  margin-bottom: 16px;
  border-bottom: 1px solid var(--line);
  font-size: 13px;
}
header,
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 12px;
  align-items: center;
}
header strong {
  font-size: 15px;
}
header span,
.actions span {
  color: var(--muted);
  font-size: 12px;
}
.path,
p {
  line-height: 1.55;
  overflow-wrap: anywhere;
  user-select: text;
  margin: 8px 0;
}
.path {
  background: var(--panel);
  border-radius: var(--radius);
  padding: 8px 12px;
  border: 1px solid var(--line);
}
.path.target {
  border-color: var(--a);
}
p:not(.error) {
  color: var(--muted);
}
button:not(.primary) {
  color: var(--a);
}
</style>
