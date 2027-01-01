<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { doc, inspecting } from '../flow/editor'
import type { Block } from '../flow/types'
import { target, tab, panel } from './state'
import { observe } from './monitor'
import { currentStep, stageText } from './protocol'
import { fileUrl } from './assets'
import { observation } from './observers'
import SparkChart from './SparkChart.vue'
const props = defineProps<{ node: Block }>()
const source = computed(() => doc.value.edges.find((e) => e.target === props.node.id)?.source)
const saved = computed(() => (source.value ? observation(doc.value.id, source.value) : undefined))
const run = computed(() =>
  !inspecting.value || saved.value?.row.id === inspecting.value ? saved.value?.row : undefined,
)
const data = computed(() => saved.value?.report)
const points = computed(() => saved.value?.points ?? [])
const images = computed(() => data.value?.samples ?? [])
function open() {
  if (run.value && target.value?.id !== run.value.id) void observe(run.value.id)
  panel.value = true
  tab.value = props.node.kind === 'gallery' ? '样图' : props.node.kind === 'artifacts' ? '产物' : '指标'
}
</script>
<template>
  <button class="observer" @click="open">
    <template v-if="run && node.kind === 'gallery'">
      <img
        v-if="images.length && images.at(-1)?.id"
        :src="fileUrl(run.id, images.at(-1)!)"
        :alt="tx('最近样图')"
      />
      <span>
        {{ data ? tx('{0} 张已核验样图', images.length) : tx('查看采样记录') }} · {{ run.id.slice(0, 6) }}
      </span>
    </template>
    <span v-else-if="run && node.kind === 'artifacts'">
      {{
        data
          ? tx('{0} 个保存点 · {1} 份权重', data.checkpoints.length, data.exports.length)
          : tx('查看保存点与权重')
      }}
      <br />
      {{ run.id.slice(0, 6) }}
    </span>
    <template v-else-if="run">
      <SparkChart v-if="points.length" small :points="points" />
      <span>
        {{
          tx(
            '{0} · {1} · {2} / {3} 步',
            run.id.slice(0, 6),
            stageText(run),
            currentStep(run) || '—',
            run.plan.total_steps || '—',
          )
        }}
      </span>
    </template>
    <span v-else>{{ source ? tx('选择该分支的运行记录') : tx('请连接训练任务') }}</span>
  </button>
</template>
<style scoped>
.observer img {
  height: 46px;
  object-fit: contain;
}
.observer {
  position: absolute;
  bottom: 6px;
  left: 10px;
  right: 10px;
  height: 78px;
  display: flex;
  flex-direction: column;
  align-items: stretch;
  font-size: 12px;
  color: var(--muted);
}
</style>
