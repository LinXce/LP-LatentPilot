<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { doc } from '../flow/editor'
import { label } from '../flow/labels'
import { parameterRows } from '../flow/parameterRows'
import { sliderKeys, sliderMode, isTextSlider } from '../flow/slider'
import type { Block } from '../flow/types'
import { providers } from '../flow/valueLinks'
import ParameterFields from './ParameterFields.vue'
import SliderMode from './SliderMode.vue'
import { focusSetting } from './setup'
import { showLibrary, supportsPairs } from '../library/state'

const props = defineProps<{ node: Block }>()
const text = computed(() => isTextSlider(props.node.params))
const fields = computed(() =>
  parameterRows(props.node).filter((row) => row.order < 99 && row.key !== sliderMode),
)
const linked = computed(() => {
  const sources = providers(doc.value, props.node)
  return sliderKeys(props.node.params).filter((key) => sources.has(key))
})
</script>

<template>
  <div class="slider-setup">
    <SliderMode :node="node" compact />
    <button v-if="supportsPairs && !text" class="source-link" @click="showLibrary('dataset', node.id)">
      {{ tx('从数据集库选择配对图片') }}
    </button>
    <p class="source-hint">
      {{
        text
          ? tx('三条描述保持主体一致，只改变要调节的属性。')
          : tx('两侧按子目录和文件名配对，图片尺寸要相同。')
      }}
    </p>
    <div class="slider-fields">
      <ParameterFields :current="node" :fields="fields" :prefix="'setup-' + node.id + '-'" />
    </div>
    <button
      v-for="key in linked"
      :key="key"
      type="button"
      class="source-link"
      @click="focusSetting(node.id, key)"
    >
      {{ tx('{0} · 编辑共享参数', label(key)) }}
    </button>
  </div>
</template>

<style scoped>
.slider-setup {
  grid-column: 2/-1;
  min-width: 0;
}
.source-hint {
  margin: 8px 0 2px;
  font-size: 12px;
  color: var(--muted);
}
.slider-fields {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  column-gap: 14px;
}
.slider-fields :deep(.setting-cell:has(textarea[id$='data.slider_target'])) {
  grid-column: 1/-1;
}
.slider-fields :deep(.field) {
  padding: 5px 0;
}
.slider-fields :deep(.field-head) {
  margin-bottom: 4px;
}
.slider-fields :deep(textarea) {
  height: 3.6em;
  resize: vertical;
}
.source-link {
  color: var(--a);
  font-size: 12px;
  padding: 4px 0;
}
@media (max-width: 540px) {
  .slider-fields {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
