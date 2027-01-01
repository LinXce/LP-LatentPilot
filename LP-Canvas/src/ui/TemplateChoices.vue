<script setup lang="ts">
import { Check, FilePlus2 } from '@lucide/vue'
import type { Template } from '../flow/trainingTemplates'

type Choice = Template & { group: string }
defineProps<{ items: Choice[]; selection?: string; wide?: boolean }>()
defineEmits<{ choose: [index: number] }>()

function label(item: Choice) {
  return item.group && item.title.startsWith(item.group + ' ')
    ? item.title.slice(item.group.length).replace(/^\s*·?\s*/, '')
    : item.title
}
</script>
<template>
  <div class="template-choices" :class="{ wide }">
    <template v-for="(item, index) in items" :key="item.title">
      <h4 v-if="item.group && item.group !== items[index - 1]?.group" class="template-heading">
        {{ item.group }}
      </h4>
      <button
        type="button"
        :class="{ 'blank-choice': !item.group }"
        :aria-pressed="selection === undefined ? undefined : item.title === selection"
        :aria-label="item.title"
        :title="item.title + '　' + item.summary"
        @click="$emit('choose', index)"
      >
        <FilePlus2 v-if="!item.group" :size="15" />
        <span>{{ label(item) }}</span>
        <Check v-if="item.title === selection" :size="15" />
      </button>
    </template>
  </div>
</template>
<style scoped>
.template-choices {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 2px 4px;
}
.template-choices button {
  min-height: 34px;
  min-width: 0;
  justify-content: flex-start;
  gap: 6px;
  padding: 6px 8px;
  font-size: 13px;
  white-space: normal;
  text-align: left;
}
.template-choices span {
  flex: 1;
}
.template-choices .blank-choice {
  margin-bottom: 5px;
  border: 1px solid var(--line);
}
@media (min-width: 960px) {
  .wide {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
.template-choices button[aria-pressed='true'] {
  color: white;
  background: var(--klein);
  border-color: var(--klein);
  box-shadow: 2px 2px var(--offset);
}
</style>
