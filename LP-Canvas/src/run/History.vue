<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref, computed, watch, shallowRef, defineAsyncComponent } from 'vue'
import { Workflow, Copy, FileOutput, CopyCheck } from '@lucide/vue'
import { target } from './state'
import type { Snapshot } from './protocol'
import { requestSnapshot, derive, viewGraph, creating } from './history'
import { doc, saveText, parameterMode } from '../flow/editor'
import { differences } from '../flow/documents'
import { online, snapshot } from '../client'
const reuse = ref(false)
const ReusePanel = defineAsyncComponent(() => import('./ReusePanel.vue'))
const record = shallowRef<Snapshot>(),
  error = ref('')
watch(
  () => target.value?.id,
  async (id, _, onCleanup) => {
    record.value = undefined
    reuse.value = false
    error.value = ''
    if (!id) return
    let active = true
    onCleanup(() => (active = false))
    try {
      const value = await requestSnapshot(id)
      if (active) record.value = value
    } catch (e) {
      if (active) error.value = String(e)
    }
  },
  { immediate: true },
)
const delta = computed(() => {
  const info = record.value
  if (!info || !doc.value.nodes.some((n) => n.id === info.target && n.kind === 'train')) return
  return differences(info.flow, doc.value, info.target)
})
const text = (v: unknown) => (v === undefined ? tx('未指定') : JSON.stringify(v))
</script>
<template>
  <div class="scroll history" v-if="target && record">
    <div class="flex-row commands">
      <button class="outline" :aria-expanded="reuse" @click="reuse = !reuse">
        <CopyCheck :size="14" />
        {{ tx('复用部分参数') }}
      </button>
      <button class="outline" @click="viewGraph(target.id, record)">
        <Workflow :size="14" />
        {{ parameterMode ? tx('查看只读参数') : tx('查看只读画布') }}
      </button>
      <button class="outline" :disabled="creating || !online" @click="derive(target.id)">
        <Copy :size="14" />
        {{ tx('复制为新工作流') }}
      </button>
      <button
        @click="
          saveText(target.name + '-' + target.id.slice(0, 7) + '.lpflow.json', JSON.stringify(record.flow))
        "
      >
        <FileOutput :size="14" />
        {{ tx('导出任务工作流') }}
      </button>
      <button @click="saveText(target.name + '-' + target.id.slice(0, 7) + '.toml', record.native)">
        <FileOutput :size="14" />
        {{ tx('导出训练参数') }}
      </button>
    </div>
    <ReusePanel
      v-if="reuse"
      :key="target.id"
      :record="record"
      :source="target.name + ' · ' + target.id.slice(0, 7)"
      @close="reuse = false"
    />
    <p>
      {{
        tx(
          '提交时的工作流　{0} · 第 {1} 版　引擎 {2}',
          record.flow.name,
          record.flow.revision,
          record.engine,
        )
      }}
    </p>
    <p v-if="record.engine !== snapshot.capabilities.engine_version" class="warning">
      {{ tx('引擎版本已变更，复制后请在预检中核对生效配置。') }}
    </p>
    <details v-if="delta?.length">
      <summary class="warning">{{ tx('与当前画布同编号分支有 {0} 处输入差异', delta.length) }}</summary>
      <p v-for="d in delta" :key="d.key">{{ d.key }}　{{ text(d.before) }} → {{ text(d.after) }}</p>
    </details>
    <p v-else-if="delta">{{ tx('同编号分支的显式参数与连线一致') }}</p>
    <p v-else>{{ tx('当前画布没有此训练节点') }}</p>
    <details>
      <summary>{{ tx('生效配置与校验摘要') }}</summary>
      <p>
        {{ tx('配置　{0}', record.signature) }}
        <br />
        {{ tx('数据　{0}', record.input_digest) }}
      </p>
      <pre>{{ JSON.stringify(record.config, null, 2) }}</pre>
    </details>
    <details>
      <summary>{{ tx('提交时的原生配置') }}</summary>
      <pre>{{ record.native }}</pre>
    </details>
  </div>
  <div v-else class="tip">{{ error || tx('正在读取快照…') }}</div>
</template>
<style scoped>
.history {
  font-size: 13px;
  overflow-wrap: anywhere;
  color: var(--muted);
}
.history summary {
  cursor: pointer;
  padding: 6px 0;
}
.history pre {
  font: 12px/1.6 var(--mono);
  white-space: pre-wrap;
}
.commands {
  flex-wrap: wrap;
  color: var(--fg);
}
.commands > button {
  padding: 5px 8px;
}
</style>
