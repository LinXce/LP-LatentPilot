<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { Blocks, Expand, SlidersHorizontal } from '@lucide/vue'
import { readonly } from '../flow/editor'
import { specs } from '../client'
import { openPresets, pinnedRows, selectedBundle, setCompact } from '../flow/presetActions'
import ParameterFields from './ParameterFields.vue'

const entries = computed(
  () =>
    selectedBundle.value?.nodes
      .map((node) => ({ node, rows: pinnedRows(node) }))
      .filter((x) => x.rows.length) ?? [],
)
</script>
<template>
  <div v-if="selectedBundle" class="scroll bundle-inspector">
    <h3>
      <Blocks :size="18" />
      {{ selectedBundle.name }}
    </h3>
    <div v-if="!readonly" class="controls">
      <button @click="openPresets('wrap')">
        <SlidersHorizontal :size="15" />
        {{ tx('选择常用参数') }}
      </button>
      <button @click="setCompact(selectedBundle.group, false)">
        <Expand :size="15" />
        {{ tx('展开节点') }}
      </button>
    </div>
    <p v-if="!entries.length" class="tip">{{ tx('暂时没有可编辑的常用参数。展开后可以查看所有节点。') }}</p>
    <section v-for="{ node, rows } in entries" :key="node.id">
      <h4>{{ node.label || specs[node.kind]?.title }}</h4>
      <ParameterFields :current="node" :fields="rows" :prefix="'bundle-' + node.id + '-'" />
    </section>
  </div>
</template>
<style scoped>
.bundle-inspector h3,
.controls,
.controls button {
  display: flex;
  align-items: center;
  gap: 7px;
}
h3 {
  font-size: 15px;
  overflow-wrap: anywhere;
}
h4 {
  margin: 15px 0 9px;
  border-top: 1px solid var(--line);
  padding-top: 12px;
}
.controls {
  flex-wrap: wrap;
}
.controls button {
  color: var(--a);
  border: 1px solid var(--border);
  padding: 6px 9px;
}
</style>
