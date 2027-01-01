<script setup lang="ts">
import { computed, ref } from 'vue'
import { ChevronDown, Plus, FoldHorizontal, ArrowUpRight, Zap } from '@lucide/vue'
import { doc, readonly, jump } from '../flow/editor'
import { toggleParts } from '../flow/moduleActions'
import { parts } from '../flow/modules'
import { specs } from '../client'
import type { Block } from '../flow/types'

const props = defineProps<{ host: Block }>()
const items = computed(() => parts(doc.value, props.host, specs.value))
const active = computed(() => items.value.filter((p) => p.source).length)
const open = ref(false)
const policy = computed(() => {
  if (props.host.kind !== 'runtime' || !specs.value.kernels) return
  const precision = items.value.find((p) => p.kind === 'precision')?.source
  return precision && parts(doc.value, precision, specs.value).find((p) => p.kind === 'kernels')?.source
})
</script>
<template>
  <section v-if="items.length" class="module-box" :class="{ expanded: open }">
    <div class="module-bar">
      <button :aria-expanded="open" @click="open = !open">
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
    <template v-if="open || active">
      <div v-for="item in items.filter((p) => open || p.source)" :key="item.kind" class="module-entry">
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
      <p v-if="open" class="tip">
        断开连线可恢复本地草稿。合并会写回组件当前值，保留其他分支的连接。导出只保存生效来源。
      </p>
    </template>
  </section>
</template>
