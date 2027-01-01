<script setup lang="ts">
import { computed } from 'vue'
import { ChevronDown, Plus, FoldHorizontal, ArrowUpRight, Zap } from '@lucide/vue'
import { doc, readonly, jump } from '../flow/editor'
import { toggleParts } from '../flow/moduleActions'
import { parts } from '../flow/modules'
import { specs } from '../client'
import { folds, rememberDetails } from '../theme'
import type { Block } from '../flow/types'

const props = defineProps<{ host: Block }>()
const items = computed(() => parts(doc.value, props.host, specs.value))
const active = computed(() => items.value.filter((p) => p.source).length)
const promptInput = computed(() => items.value.find((p) => p.kind === 'prompts'))
const key = computed(() => JSON.stringify([doc.value.id, props.host.id, 'inputs']))
const open = computed(() => !folds.value.split('\n').includes(key.value))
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
      {{ readonly ? '查看' : '编辑' }}采样提示词
    </button>
    <button
      v-else-if="!readonly"
      class="outline prompt-jump"
      :disabled="promptInput.invalid"
      @click="toggleParts(host, false, 'prompts')"
    >
      <Plus :size="15" />
      接入采样提示词
    </button>
  </template>
  <section v-else-if="items.length" class="module-box" :class="{ expanded: open }">
    <div class="module-bar">
      <button :aria-expanded="open" @click="rememberDetails(key, !open)">
        <ChevronDown :size="14" :class="{ rotated: !open }" />
        组件输入
        <span>{{ active }} / {{ items.length }}</span>
      </button>
      <button v-if="!readonly && active < items.length" @click="toggleParts(host, false)">全部拆分</button>
      <button v-if="active && !readonly" @click="toggleParts(host, true)">全部合并</button>
    </div>
    <div v-if="host.kind === 'runtime' && specs.kernels && !readonly" class="module-entry">
      <button @click="toggleParts(host, false, 'kernels')">
        <Zap :size="14" />
        {{ policy ? '查看融合算子' : '拆出融合算子' }}
      </button>
    </div>
    <template v-if="open">
      <div v-for="item in items" :key="item.kind" class="module-entry">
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
          {{ item.source ? '合并' : '拆分' }}
        </button>
      </div>
      <p class="tip">
        断开连线可恢复本地草稿。合并会写回组件当前值，保留其他分支的连接。导出只保存生效来源。
      </p>
    </template>
  </section>
</template>
