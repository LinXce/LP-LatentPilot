<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { Plus, Undo2, ChevronRight } from '@lucide/vue'
import { doc, edit, focus, readonly, select } from '../flow/editor'
import { modelChain } from '../flow/graph'
import { durationKey, epochs } from '../flow/duration'
import { effective } from '../flow/modules'
import { appendStage, detachStage, maxStages } from '../flow/stages'
import { snapshot } from '../client'
import type { Block } from '../flow/types'

const props = defineProps<{ task: Block }>()
const chain = computed(() => modelChain(doc.value, props.task.id))
const rows = computed(() =>
  chain.value.stages.map((n) => {
    const p = effective(doc.value, n)
    const duration = durationKey(p)
    return {
      id: n.id,
      duration: String(p[duration] ?? 100) + (duration === epochs ? tx(' 轮') : tx(' 步')),
      rate: p['training.learning_rate'] ?? tx('随优化器'),
    }
  }),
)
function locate(id: string) {
  select(id)
  focus.value = { id }
}
function append() {
  const result = appendStage(doc.value, props.task)
  if (result && edit(result.change)) locate(result.stage.id)
}
function detach() {
  const change = detachStage(doc.value, props.task)
  if (change) edit(change)
}
</script>

<template>
  <section
    v-if="chain.adapter && snapshot.capabilities.features.includes('training_stages')"
    class="training-stages"
  >
    <header>
      <strong v-if="rows.length">{{ tx('{0} 个训练阶段', rows.length) }}</strong>
      <button
        v-if="!readonly"
        :disabled="rows.length >= maxStages"
        @click="append"
        :title="tx('在当前训练任务前插入一个阶段')"
      >
        <Plus :size="14" />
        {{ tx('添加训练阶段') }}
      </button>
    </header>
    <template v-if="rows.length">
      <button class="stage-link" v-for="(r, i) in rows" :key="r.id" @click="locate(r.id)">
        <b>{{ tx('第 {0} 段', i + 1) }}</b>
        <span>{{ r.duration }}</span>
        <span>{{ r.rate }}</span>
        <ChevronRight :size="13" />
      </button>
      <small>{{ tx('总步数由各段相加，预检时换算轮次。断开全部阶段后恢复原训练总量。') }}</small>
      <button v-if="!readonly" @click="detach" :title="tx('保留其他训练任务正在使用的阶段，可撤销')">
        <Undo2 :size="13" />
        {{ tx('移除末段') }}
      </button>
    </template>
  </section>
</template>

<style scoped>
.training-stages {
  display: grid;
  gap: 6px;
  margin-block: 10px;
  font-size: 12px;
}
header,
button {
  display: flex;
  align-items: center;
  gap: 5px;
}
header {
  justify-content: space-between;
}
button {
  width: fit-content;
  padding: 5px 9px;
  color: var(--a);
  border: 1px solid var(--accent-line);
}
.stage-link {
  display: grid;
  grid-template-columns: auto 1fr auto 14px;
  width: 100%;
  text-align: left;
  gap: 12px;
  background: var(--panel);
}
button:hover {
  background: var(--active);
}
small {
  line-height: 1.6;
  color: var(--muted);
  font-size: 12px;
}
</style>
