<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onMounted, onScopeDispose, ref, watch } from 'vue'
import { Bot, Check } from '@lucide/vue'
import { fetchItem, type Item } from './state'

const props = defineProps<{ row: Item; index: number; busy: boolean }>()
const emit = defineEmits<{ changed: [id: string, revision: number] }>()
const state = ref<'idle' | 'copied' | 'manual'>('idle')
const instruction = computed(() => {
  const { kind, id, revision, collection } = props.row
  const reference = { kind, id, revision, ...(collection ? { group: props.index } : {}) }
  return [
    tx('LP-LatentPilot 本机资源库'),
    JSON.stringify(reference),
    tx('可用 lp_get 读取该 id，或在套件根目录用 PowerShell 运行下行命令。'),
    `'${JSON.stringify({ id })}' | .\\lp-agent.cmd get --input -`,
    tx(
      '先核对版本。按我的要求先 plan 预览，再用相同请求和 digest 执行 apply。版本不符时先说明差异。不要启动训练。接口见 LP-Trainer/docs/19-Agent接入.md。',
    ),
  ].join('\n')
})
watch(instruction, () => {
  state.value = 'idle'
})
async function copy() {
  const text = instruction.value
  try {
    await navigator.clipboard.writeText(text)
    if (instruction.value === text) state.value = 'copied'
  } catch {
    if (instruction.value === text) state.value = 'manual'
  }
}

// Only recheck a handed-off item when the user returns. Never poll or replace the canvas draft.
let checking = false
const abort = new AbortController()
async function onReturn() {
  if (checking || state.value === 'idle' || props.busy) return
  const current = props.row
  checking = true
  try {
    const next = await fetchItem(current.id, AbortSignal.any([abort.signal, AbortSignal.timeout(5000)]))
    if (!abort.signal.aborted && props.row === current && !props.busy && next.revision !== current.revision)
      emit('changed', next.id, next.revision)
  } catch {
    // Keep the selection on intermittent disconnects. The shelf has a manual refresh action.
  } finally {
    checking = false
  }
}
onMounted(() => window.addEventListener('focus', onReturn))
onScopeDispose(() => {
  abort.abort()
  window.removeEventListener('focus', onReturn)
})
</script>

<template>
  <div class="shelf-title">
    <h2>{{ row.name }}</h2>
    <button
      class="agent-copy"
      :title="tx('复制条目编号和版本给本机 Agent，不含路径和训练内容')"
      :aria-label="tx('复制给 Agent')"
      @click="copy"
    >
      <Check v-if="state === 'copied'" />
      <Bot v-else />
      {{ state === 'copied' ? tx('已复制') : tx('复制给 Agent') }}
    </button>
  </div>
  <p v-if="state === 'copied'" role="status">
    {{ tx('已复制第 {0} 版引用。粘贴给 Agent 后，告诉它要改什么。', row.revision) }}
  </p>
  <label v-if="state === 'manual'" class="agent-manual">
    {{ tx('剪贴板不可用，请手动复制给 Agent') }}
    <textarea
      readonly
      rows="4"
      :value="instruction"
      @focus="($event.target as HTMLTextAreaElement).select()"
    />
  </label>
</template>

<style scoped>
.shelf-title {
  display: flex;
  gap: 10px;
  align-items: flex-start;
  justify-content: space-between;
  margin-bottom: 4px;
}
.shelf-title h2 {
  min-width: 0;
  margin: 4px 0;
}
.agent-copy {
  flex: none;
  color: var(--a);
  font-size: 13px;
  padding: 5px 8px;
}
.agent-manual {
  color: var(--muted);
  font-size: 13px;
}
.agent-manual textarea {
  display: block;
  width: 100%;
  margin: 6px 0;
  font:
    12px/1.55 var(--mono),
    var(--sans);
}
</style>
