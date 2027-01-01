<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ArrowLeftRight } from '@lucide/vue'
import { computed } from 'vue'
import PathPicker from '../ui/PathPicker.vue'
import type { Value } from '../flow/types'
import type { Collection } from './collections'

const group = defineModel<Collection>({ required: true })
const paths = computed<(Value | undefined)[]>(() =>
  group.value.entries.map((entry) => entry.params['data.directory']),
)
function change(next: (Value | undefined)[]) {
  group.value = {
    ...group.value,
    entries: group.value.entries.map((entry, i) => ({
      ...entry,
      params: { 'data.recursive': true, ...(next[i] ? { 'data.directory': next[i] } : {}) },
    })),
  }
}
function set(i: number, value?: Value) {
  const next = paths.value.slice()
  next[i] = value
  change(next)
}
</script>

<template>
  <div class="pair-editor">
    <div class="directions">
      <span>{{ tx('负向 −1　←　底模 0　→　正向 +1') }}</span>
      <button class="outline" type="button" @click="change([...paths].reverse())">
        <ArrowLeftRight :size="15" />
        {{ tx('对调目录') }}
      </button>
    </div>
    <div v-for="(entry, i) in group.entries" :key="i" class="entry-field">
      <span>{{ tx('{0}目录', entry.name) }}</span>
      <PathPicker
        field="data.directory"
        :control-label="tx('{0}目录', entry.name)"
        :control-id="'pair-path-' + i"
        :value="paths[i]"
        @change="set(i, $event)"
      />
    </div>
    <p class="pair-note">
      {{ tx('递归读取子目录，按相对文件名配对。两端使用相同尺寸，扩展名可以不同。') }}
    </p>
    <label class="entry-field">
      {{ tx('共用文本标签（选填）') }}
      <textarea
        rows="2"
        maxlength="4096"
        :value="group.caption"
        :placeholder="tx('填写两端共同的中性描述，留空时沿用同名 .txt')"
        @input="group = { ...group, caption: ($event.target as HTMLTextAreaElement).value }"
      ></textarea>
      <small>{{ tx('只填入空的中性提示词，保留已有提示词和原始文件。') }}</small>
    </label>
    <label class="entry-field">
      {{ tx('备注') }}
      <textarea
        rows="2"
        maxlength="2048"
        :value="group.note"
        @input="group = { ...group, note: ($event.target as HTMLTextAreaElement).value }"
      ></textarea>
    </label>
  </div>
</template>
<style scoped>
.directions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 16px;
  font-size: 13px;
  color: var(--a);
}
.pair-note {
  font-size: 13px;
  color: var(--muted);
  line-height: 1.6;
}
</style>
