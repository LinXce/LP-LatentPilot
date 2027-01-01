<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { nextTick, useId } from 'vue'
import { Check, ChevronDown, FilePlus2 } from '@lucide/vue'
import type { templateList } from '../flow/templateSearch'
import type { MossVariant } from '../flow/trainingTemplates'

const props = defineProps<{
  catalog: ReturnType<typeof templateList>
  selection?: string
  wide?: boolean
  searching?: boolean
}>()
const emit = defineEmits<{ choose: [index: number]; variant: [value: MossVariant]; toggle: [] }>()
const radioName = useId()
async function toggleExamples(event: MouseEvent) {
  const button = event.currentTarget as HTMLButtonElement
  emit('toggle')
  await nextTick()
  if (props.catalog.expanded) button.scrollIntoView({ block: 'start' })
}
</script>
<template>
  <template v-for="(items, section) in catalog.sections" :key="section">
    <button
      v-if="section && catalog.collapsible"
      type="button"
      class="more-examples"
      :aria-expanded="catalog.expanded"
      @click="toggleExamples"
    >
      <ChevronDown :size="15" />
      {{ tx('更多示例') }}
      <span>{{ searching ? tx('{0} 个匹配项', catalog.count) : tx('采样、续训与对比') }}</span>
    </button>
    <div
      v-if="items.length"
      class="template-choices"
      :class="{ wide, goals: items.some((t) => t.start?.purpose === 'Slider LoRA') }"
    >
      <template
        v-for="(item, index) in items"
        :key="item.start ? item.group + item.start.purpose : item.title"
      >
        <div v-if="item.group && item.group !== items[index - 1]?.group" class="section-title">
          <h4 class="template-heading">{{ item.group }}</h4>
          <template v-if="item.start?.variant">
            <div
              v-if="catalog.variants.length > 1"
              class="model-variant"
              role="radiogroup"
              :aria-label="tx('MOSS-Image 底模版本')"
            >
              <label v-for="v in catalog.variants" :key="v" :title="tx('使用 MOSS-Image {0} 权重', v)">
                <input
                  type="radio"
                  :name="radioName"
                  :checked="catalog.variant === v"
                  @change="$emit('variant', v)"
                />
                {{ v }}
              </label>
            </div>
            <span v-else class="only-variant">{{ catalog.variant }}</span>
          </template>
        </div>
        <button
          type="button"
          class="template-choice"
          :class="{ 'blank-choice': !item.group }"
          :aria-pressed="selection === undefined ? undefined : item.title === selection"
          :aria-label="item.title"
          :title="item.title + '　' + item.summary"
          @click="$emit('choose', catalog.items.indexOf(item))"
        >
          <FilePlus2 v-if="!item.group" :size="15" />
          <span v-if="item.start" class="purpose">
            <strong>{{ tx(item.start.purpose) }}</strong>
            <small>{{ item.start.detail }}</small>
          </span>
          <span v-else>{{ item.title }}</span>
          <Check v-if="item.title === selection" :size="15" />
        </button>
      </template>
    </div>
  </template>
</template>
<style scoped>
.template-choices {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 4px 8px;
}
.section-title {
  grid-column: 1 / -1;
  display: flex;
  align-items: center;
  margin: 8px 8px 4px;
  gap: 8px;
}
.section-title:first-child {
  margin-top: 1px;
}
.template-heading {
  flex: 1;
  min-width: 0;
  margin: 0;
  color: var(--muted);
  font-size: 13px;
  white-space: nowrap;
}
.model-variant {
  display: inline-flex;
  padding: 2px;
  border-radius: var(--radius);
  background: var(--raised);
}
.model-variant label {
  display: flex;
  align-items: center;
  gap: 4px;
  border-radius: var(--radius-sm);
  min-height: 24px;
  padding: 0 7px;
  font-size: 12px;
  font-weight: 550;
  cursor: pointer;
  transition:
    background 0.13s,
    color 0.13s;
}
.model-variant label:hover {
  background: var(--raised);
}
.model-variant label:has(:checked) {
  color: var(--a);
  background: var(--surface);
  box-shadow: 0 1px 2px var(--offset);
}
:where([data-design='classic']) .model-variant label:has(:checked) {
  color: var(--selection-fg);
  background: var(--selection-bg);
  box-shadow: none;
}
.model-variant label:has(:focus-visible) {
  outline: 2px solid var(--a);
  outline-offset: 2px;
}
.model-variant input {
  appearance: none;
  color: inherit;
  flex: 0 0 11px;
  max-width: 11px;
  height: 11px;
  margin: 0;
  padding: 0;
  border-radius: 50%;
  border: 1px solid currentColor;
  background: transparent;
  outline: none;
  box-shadow: none;
  cursor: pointer;
}
.model-variant input:checked {
  background: radial-gradient(circle, currentColor 38%, transparent 45%);
}
.only-variant {
  font-size: 12px;
  color: var(--a);
  font-weight: 600;
}
.template-choice {
  min-height: 32px;
  min-width: 0;
  justify-content: flex-start;
  gap: 6px;
  padding: 8px;
  font-size: 13px;
  white-space: normal;
  text-align: left;
}
.template-choice span {
  flex: 1;
}
.purpose {
  display: grid;
  gap: 4px;
}
.purpose strong {
  white-space: nowrap;
  font-weight: 600;
}
.template-choices:not(.wide) {
  container-type: inline-size;
  row-gap: 2px;
}
.template-choices:not(.wide) .section-title {
  margin: 5px 6px 1px;
}
.template-choices:not(.wide) .template-choice {
  min-height: 31px;
  padding-block: 4px;
}
@container (min-width: 240px) {
  .purpose {
    display: flex;
    align-items: center;
    gap: 8px;
  }
}
.purpose small,
.more-examples span {
  font-size: 12px;
  color: var(--muted);
}
.template-choices .blank-choice {
  margin-bottom: 3px;
  border: 1px solid var(--line);
}
@media (min-width: 960px) {
  .wide {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .wide.goals {
    grid-template-columns: repeat(auto-fit, minmax(min(140px, 100%), 1fr));
  }
  .wide.goals .purpose {
    display: grid;
    align-content: start;
    gap: 4px;
  }
  .wide.goals .template-choice {
    align-items: flex-start;
  }
}
.template-choice[aria-pressed='true'] {
  color: var(--selection-fg);
  background: var(--selection-bg);
}
.template-choice[aria-pressed='true'] small {
  color: inherit;
}
.more-examples {
  display: flex;
  justify-content: flex-start;
  width: 100%;
  padding: 8px;
  margin: 8px 0 4px;
  font-size: 13px;
  background: var(--panel);
  color: var(--a);
}
.template-choices:not(.wide) + .more-examples {
  margin: 5px 0 0;
  padding-block: 6px;
}
.more-examples span {
  margin-left: auto;
}
.more-examples svg {
  transition: transform 0.15s;
}
.more-examples[aria-expanded='true'] svg {
  transform: rotate(180deg);
}
</style>
