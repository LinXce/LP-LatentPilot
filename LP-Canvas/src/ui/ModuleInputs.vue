<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ChevronDown, Plus, FoldHorizontal, ArrowUpRight, Zap } from '@lucide/vue'
import { doc, readonly, jump } from '../flow/editor'
import { toggleParts } from '../flow/moduleActions'
import { parts } from '../flow/modules'
import { directOperators, policyOf } from '../flow/acceleration'
import { specs } from '../client'
import { folds, rememberDetails } from '../theme'
import type { Block } from '../flow/types'

const props = defineProps<{ host: Block }>()
const acceleration = computed(() => props.host.kind === 'runtime' && !!specs.value.runtime?.strategies)
const items = computed(() => {
  const inputs = parts(doc.value, props.host, specs.value)
  if (!acceleration.value) return inputs
  const order = [...directOperators, 'precision', 'cache']
  return inputs.sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind))
})
const active = computed(() => items.value.filter((p) => p.source).length)
const groups = computed(() => {
  if (!acceleration.value) return [{ title: '', inputs: items.value }]
  return [
    { title: tx('训练算子'), inputs: items.value.filter((p) => directOperators.includes(p.kind)) },
    { title: tx('精度与缓存'), inputs: items.value.filter((p) => !directOperators.includes(p.kind)) },
  ].filter((group) => group.inputs.length)
})
const promptInput = computed(() => items.value.find((p) => p.kind === 'prompts'))
const key = computed(() => JSON.stringify([doc.value.id, props.host.id, 'inputs']))
const compact = computed(() => acceleration.value && policyOf(props.host) !== 'custom')
const openKey = computed(() => (compact.value ? key.value + '-operator-list' : key.value))
const open = computed(() => folds.value.split('\n').includes(openKey.value) === compact.value)
const policy = computed(() => {
  if (props.host.kind !== 'runtime' || !specs.value.kernels) return
  const precision = items.value.find((p) => p.kind === 'precision')?.source
  return precision && parts(doc.value, precision, specs.value).find((p) => p.kind === 'kernels')?.source
})
</script>
<template>
  <template v-if="promptInput">
    <button
      v-if="promptInput.source"
      class="outline prompt-jump"
      @click="jump(promptInput.source.id, 'sample.prompts')"
    >
      <ArrowUpRight :size="15" />
      {{ tx('{0}采样提示词', readonly ? tx('查看') : tx('编辑')) }}
    </button>
    <button
      v-else-if="!readonly"
      class="outline prompt-jump"
      :disabled="promptInput.invalid"
      @click="toggleParts(host, false, 'prompts')"
    >
      <Plus :size="15" />
      {{ tx('接入采样提示词') }}
    </button>
  </template>
  <section v-else-if="items.length" class="module-box" :class="{ expanded: open }">
    <div class="module-bar">
      <button :aria-expanded="open" @click="rememberDetails(openKey, compact ? open : !open)">
        <ChevronDown :size="14" :class="{ rotated: !open }" />
        {{ acceleration ? tx('按需拆分算子') : tx('组件输入') }}
        <span v-if="!acceleration">{{ active }} / {{ items.length }}</span>
        <span v-else-if="active && !open">{{ tx('已接 {0} 项', active) }}</span>
      </button>
      <button
        v-if="!readonly && active < items.length && (!compact || open)"
        @click="toggleParts(host, false)"
      >
        {{ tx('全部拆分') }}
      </button>
      <button v-if="active && !readonly && (!compact || open)" @click="toggleParts(host, true)">
        {{ tx('全部合并') }}
      </button>
    </div>
    <div
      v-if="host.kind === 'runtime' && specs.kernels && !readonly && (!compact || policy)"
      class="module-entry"
    >
      <button @click="toggleParts(host, false, 'kernels')">
        <Zap :size="14" />
        {{ policy ? tx('查看融合算子') : tx('拆出融合算子') }}
      </button>
    </div>
    <template v-if="open">
      <p v-if="acceleration" class="tip">
        {{ tx('未接线的算子跟随策略。LoRA / LoKr 随微调算法切换，优化器算子在「优化器与学习率」拆分。') }}
      </p>
      <template v-for="group in groups" :key="group.title">
        <h4 v-if="group.title" class="module-section">
          {{ group.title }}
          <span>{{ group.inputs.filter((item) => item.source).length }} / {{ group.inputs.length }}</span>
        </h4>
        <div v-for="item in group.inputs" :key="item.kind" class="module-entry">
          <button v-if="item.source" @click="jump(item.source.id)">
            <ArrowUpRight :size="14" />
            {{ item.source.label || specs[item.kind].title }}
          </button>
          <span v-else>{{ specs[item.kind].title }}</span>
          <button
            v-if="!readonly"
            :disabled="item.invalid"
            :data-module="item.kind"
            @click="toggleParts(host, !!item.source, item.kind)"
          >
            <component :is="item.source ? FoldHorizontal : Plus" :size="13" />
            {{ item.source ? tx('合并') : item.invalid && acceleration ? tx('已有连线') : tx('拆分') }}
          </button>
        </div>
      </template>
      <p class="tip">{{ tx('断开可恢复草稿，合并会写回当前值，保留其他分支。仅导出生效配置。') }}</p>
    </template>
  </section>
</template>
