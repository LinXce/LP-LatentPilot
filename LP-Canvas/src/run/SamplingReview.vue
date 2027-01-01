<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { Images, Layers, SlidersHorizontal, TextCursorInput } from '@lucide/vue'
import { fileLabel, localLabel, type TrialPlan, type Quote } from './trialPlan'
import type { Artifact } from './protocol'
import SamplingLayout from './SamplingLayout.vue'
const props = defineProps<{ plan: TrialPlan; quote: Quote; single: boolean; files: Artifact[] }>()
const current = ref(0)
const sample = computed(() => props.plan.sample)
const rows = computed(() =>
  props.plan.assets.map((id) => {
    const local = props.quote.source?.weights[id]
    if (local) return { id, name: localLabel(local), info: tx('{0} 个投影', local.layers) }
    const file = props.files.find((f) => f.id === id)
    return { id, name: file ? fileLabel(file) : tx('历史权重'), info: '' }
  }),
)
</script>

<template>
  <SamplingLayout :current="current" :prompts="sample.prompts" review>
    <section class="sampling-review" :aria-label="tx('核对采样参数')">
      <header>
        <Images :size="19" />
        <h3>{{ tx('{0} · {1} 张', single ? tx('单图采样') : tx('权重对比'), quote.count) }}</h3>
        <span>
          {{ tx('{0}{1} 步去噪', plan.device ? plan.device.toUpperCase() + ' · ' : '', quote.iterations) }}
        </span>
      </header>
      <h3>
        <Layers :size="16" />
        {{ tx('权重与强度') }}
      </h3>
      <p v-if="!rows.length">{{ tx('仅使用底模') }}</p>
      <template v-else>
        <p v-if="!single">
          {{
            tx(
              '{0} 份权重 × {1} 档强度{2}，每组 {3} 条提示词',
              rows.length,
              plan.strengths.length,
              plan.baseline ? tx('，另加底模对照') : '',
              sample.prompts.length,
            )
          }}
        </p>
        <div v-for="w in rows" :key="w.id" class="weight">
          <strong>{{ w.name }}</strong>
          <small v-if="w.info">{{ w.info }}</small>
        </div>
        <p>{{ tx('强度 {0}', plan.strengths.map((n) => '× ' + n).join(tx('、'))) }}</p>
      </template>
      <h3>
        <SlidersHorizontal :size="16" />
        {{ tx('采样设置') }}
      </h3>
      <dl>
        <div>
          <dt>{{ sample.prompts.length > 1 ? tx('起始种子') : tx('种子') }}</dt>
          <dd>{{ sample.seed }}</dd>
        </div>
        <div>
          <dt>{{ tx('采样步数') }}</dt>
          <dd>{{ sample.steps }}</dd>
        </div>
        <div>
          <dt>{{ tx('引导系数') }}</dt>
          <dd>{{ sample.guidance }}</dd>
        </div>
      </dl>
      <h3>
        <TextCursorInput :size="16" />
        {{ tx('提示词与尺寸') }}
      </h3>
      <div v-for="(row, i) in sample.prompts" :key="i" class="prompt">
        <button
          v-if="sample.prompts.length > 1"
          @click="current = i"
          :aria-pressed="current === i"
          :aria-label="tx('预览提示词 {0} 的画幅', i + 1)"
        >
          {{ tx('提示词 {0} · {1} × {2} px', i + 1, row.width, row.height) }}
        </button>
        <strong v-else>{{ row.width }} × {{ row.height }} px</strong>
        <p>{{ row.prompt }}</p>
      </div>
      <div class="prompt" v-if="sample.guidance > 1 && sample.negative_prompt">
        <strong>{{ tx('负向提示词') }}</strong>
        <p>{{ sample.negative_prompt }}</p>
      </div>
      <p class="note">{{ tx('确认后加载本地模型。样图另存到独立目录，生成期间无法启动训练。') }}</p>
    </section>
  </SamplingLayout>
</template>
<style scoped>
.sampling-review {
  padding: 16px 0;
  font-size: 13px;
  overflow-wrap: anywhere;
}
h3,
header,
.weight,
dl {
  display: flex;
  gap: 8px;
  align-items: center;
}
h3 {
  font-size: 14px;
  margin: 16px 0 8px;
}
h3 svg {
  color: var(--a);
}
header {
  color: var(--a);
  background: var(--tint-bg);
  border-radius: var(--radius);
  padding: 12px 16px;
  flex-wrap: wrap;
}
header h3 {
  margin: 0;
}
header span,
small {
  font-size: 12px;
  color: var(--muted);
  margin-left: auto;
}
.weight {
  padding-block: 5px;
  min-width: 0;
}
.weight strong {
  min-width: 0;
  font-weight: 500;
}
.weight small {
  flex: none;
}
dl {
  margin: 0;
  gap: 0;
  background: var(--panel);
  border-radius: var(--radius);
  align-items: stretch;
}
dl div {
  padding: 8px;
  flex: 1;
  min-width: 0;
}
dl div + div {
  border-left: 1px solid var(--line);
}
dt {
  font-size: 12px;
  color: var(--muted);
}
dd {
  margin: 4px 0 0;
  font-weight: 600;
}
p {
  margin: 6px 0;
  line-height: 1.6;
}
.prompt strong {
  color: var(--a);
  font-size: 12px;
}
.prompt button {
  padding: 5px 9px;
  color: var(--a);
  font-size: 12px;
  border: 1px solid var(--line);
}
.prompt button[aria-pressed='true'] {
  border-color: var(--accent-line);
  background: var(--active);
}
.prompt p {
  white-space: pre-wrap;
}
.prompt + .prompt {
  margin-top: 16px;
}
.note {
  font-size: 12px;
  padding-top: 12px;
  margin-top: 16px;
  border-top: 1px solid var(--line);
  color: var(--muted);
}
</style>
