<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ArrowLeftRight } from '@lucide/vue'
import { doc, patch, readonly } from '../flow/editor'
import { branchIndex } from '../flow/branches'
import { setField } from '../flow/fields'
import { withValues, providers } from '../flow/valueLinks'
import { sliderChoices, sliderMode, pairedFields, textFields, swapSlider } from '../flow/slider'
import type { Block } from '../flow/types'
import ModeButtons from './ModeButtons.vue'

const props = defineProps<{ node: Block; compact?: boolean; disabled?: boolean }>()
const values = computed(() => withValues(doc.value, props.node))
const mode = computed(() => (values.value[sliderMode] === 'text' ? 'text' : 'paired'))
const strength = computed(() => Number(values.value['data.slider_strength'] ?? 1))
const pair = computed(() => (mode.value === 'text' ? textFields : pairedFields))
const locked = computed(() => props.disabled || readonly.value)
const canSwap = computed(
  () =>
    !locked.value &&
    pair.value.some((key) => values.value[key]) &&
    !pair.value.some((key) => providers(doc.value, props.node).has(key)),
)
function swap() {
  const active = branchIndex(doc.value).byId.get(props.node.id)
  if (active?.kind === 'slider' && canSwap.value) patch(active.id, { params: swapSlider(active.params) })
}
</script>

<template>
  <div class="slider-field" :class="{ dense: compact }">
    <div class="slider-actions">
      <ModeButtons
        class="slider-mode"
        :compact="compact"
        :title="tx('Slider LoRA 训练来源')"
        :choices="sliderChoices"
        :active="mode"
        :disabled="locked"
        @choose="(choice) => choice !== mode && setField(node, sliderMode, choice)"
      />
      <button
        v-if="!compact"
        type="button"
        class="swap"
        :disabled="!canSwap"
        @click="swap"
        :aria-label="tx('交换正负两端')"
        :title="tx('交换正负两端，共用描述保持不变')"
      >
        <ArrowLeftRight :size="15" aria-hidden="true" />
        {{ tx('对调') }}
      </button>
    </div>
    <template v-if="!compact">
      <div class="direction-scale" :aria-label="tx('导出后使用的 LoRA 权重')">
        <span>{{ tx('−{0} 负向', strength) }}</span>
        <span>{{ tx('0 底模') }}</span>
        <span>{{ tx('+{0} 正向', strength) }}</span>
      </div>
      <p class="detail">
        {{
          mode === 'paired'
            ? tx('子目录与文件名相同、尺寸相同的图片会配成一对。中性提示词留空时读取同名 .txt。')
            : tx('无需图片。保持主体和构图一致，只改要调节的属性。负向描述滑块的另一端。')
        }}
      </p>
    </template>
  </div>
</template>

<style scoped>
.slider-field {
  min-width: 0;
  width: 100%;
}
.slider-actions {
  display: flex;
  gap: 8px;
  align-items: stretch;
  flex-wrap: wrap;
}
.slider-mode {
  flex: 1 1 auto;
  min-width: 0;
}
.slider-mode :deep(button) {
  flex: 1 1 0;
  justify-content: center;
  white-space: nowrap;
}
.dense .slider-mode {
  width: 100%;
}
.swap {
  color: var(--a);
  border: 1px solid var(--accent-line);
  padding: 0 9px;
  min-height: 32px;
  gap: 5px;
}
.direction-scale {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  position: relative;
  gap: 6px;
  margin: 14px 2px 8px;
  color: var(--muted);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.direction-scale:before {
  content: '';
  position: absolute;
  top: 0;
  left: 3px;
  right: 3px;
  height: 2px;
  background: linear-gradient(to right, var(--muted), var(--line) 50%, var(--a));
}
.direction-scale span {
  position: relative;
  padding-top: 8px;
  overflow-wrap: anywhere;
}
.direction-scale span:before {
  content: '';
  position: absolute;
  top: -3px;
  width: 8px;
  height: 8px;
  background: currentColor;
  border-radius: 50%;
}
.direction-scale span:first-child:before {
  left: 0;
}
.direction-scale span:nth-child(2) {
  text-align: center;
}
.direction-scale span:nth-child(2):before {
  left: calc(50% - 3px);
  width: 6px;
  border-radius: 1px;
  background: var(--fg);
}
.direction-scale span:last-child {
  text-align: right;
  color: var(--a);
}
.direction-scale span:last-child:before {
  right: 0;
}
.slider-field .detail {
  margin: 0;
  line-height: 1.55;
  color: var(--muted);
  font-size: 12px;
}
</style>
