<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import type { SamplingDraft } from './samplingSession'
const props = defineProps<{ draft: SamplingDraft }>()
function applySlider() {
  props.draft.strengths = '-1, 1'
  props.draft.baseline = true
}
</script>
<template>
  <div class="compare-strengths">
    <label class="strength">
      {{ tx('权重强度') }}
      <input v-model="draft.strengths" :aria-label="tx('权重强度')" placeholder="0.6, 1" />
    </label>
    <div class="options">
      <label>
        <input v-model="draft.baseline" type="checkbox" />
        {{ tx('包含底模对照') }}
      </label>
      <button
        type="button"
        class="outline slider-preset"
        :title="tx('填入 −1 和 +1，并勾选底模对照。可继续修改强度。')"
        @click="applySlider"
      >
        {{ tx('滑块三档') }}
        <span aria-hidden="true">−1 · 0 · +1</span>
      </button>
    </div>
    <small>{{ tx('多档强度用逗号分开，同一提示词使用相同种子。') }}</small>
  </div>
</template>
<style scoped>
.compare-strengths {
  display: grid;
  gap: 7px;
  min-width: 0;
  margin-top: 10px;
  font-size: 13px;
}
label,
.options {
  display: flex;
  gap: 7px;
  align-items: center;
  min-width: 0;
}
.strength input {
  flex: 1;
  min-width: 0;
}
.options {
  justify-content: space-between;
  flex-wrap: wrap;
}
.options label {
  cursor: pointer;
  min-height: 30px;
}
input[type='checkbox'] {
  accent-color: var(--a);
  width: 15px;
  height: 15px;
  margin: 0;
}
.slider-preset {
  gap: 7px;
  min-height: 30px;
  padding: 4px 8px;
  font-size: 12px;
}
.slider-preset span {
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
small {
  font-size: 12px;
  line-height: 1.5;
  color: var(--muted);
}
</style>
