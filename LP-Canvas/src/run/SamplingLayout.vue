<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import FrameGuide from './FrameGuide.vue'
import type { PromptRow } from '../flow/types'
defineProps<{ prompts: PromptRow[]; current: number; review?: boolean }>()
</script>
<template>
  <div class="plan-body" :class="{ review }">
    <div class="plan-controls scroll" :aria-label="review ? tx('出图清单') : tx('生图参数')">
      <slot />
    </div>
    <FrameGuide
      v-if="prompts[current]"
      :row="prompts[current]"
      :number="current + 1"
      :multiple="prompts.length > 1"
      :review="review"
    />
  </div>
</template>
<style scoped>
.plan-body {
  display: grid;
  grid-template-columns: clamp(360px, 37%, 510px) minmax(0, 1fr);
  grid-template-rows: minmax(0, 1fr);
  height: 100%;
  min-height: 0;
}
.plan-controls {
  overflow: auto;
  overscroll-behavior: contain;
  padding: 0 var(--gutter-page);
  min-width: 0;
  border-right: 1px solid var(--line);
  background: var(--surface);
}
@container (max-width:725px) {
  .plan-body {
    display: flex;
    flex-direction: column;
    height: auto;
  }
  .plan-controls {
    overflow: visible;
    border-right: 0;
  }
  .frame-guide {
    height: clamp(235px, 42dvh, 330px);
    order: -1;
    border-bottom: 1px solid var(--line);
  }
  .review .frame-guide {
    order: 1;
    border-bottom: 0;
    border-top: 1px solid var(--line);
  }
}
@container (max-width:440px) {
  .frame-guide {
    height: clamp(220px, 38dvh, 265px);
  }
  .plan-controls {
    padding-inline: 12px;
  }
}
</style>
