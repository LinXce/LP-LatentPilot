<script setup lang="ts">
import { uiLocale, tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { fieldsFor } from '../flow/fields'
import {
  alignedSide,
  mpKey,
  sizeUpgrade,
  resolutionKey,
  sizeKey,
  rememberedMP,
  mpForSide,
} from '../flow/size'
import { megapixels } from '../flow/labels'
import type { Block } from '../flow/types'
const props = defineProps<{ node: Block; value: number }>()
const fields = computed(() => fieldsFor(props.node))
const mp = computed(() => sizeKey(props.node.params) === mpKey)
const remembered = computed(() => rememberedMP(props.node, props.value, fields.value))
</script>
<template>
  <small v-if="!mp" class="mp-limit" :title="tx('像素上限为参考边长的平方，实际尺寸以预览分桶为准')">
    {{ tx('像素上限 ≈ {0}', megapixels(value)) }}
    <template v-if="remembered && remembered !== mpForSide(value)">
      {{ tx('· 切回 MP 恢复 {0}', remembered) }}
    </template>
  </small>
  <small v-else-if="fields[mpKey]?.editorOnly" class="mp-limit warning">{{ sizeUpgrade(mpKey) }}</small>
  <small v-else class="mp-limit" :title="tx('分桶根据原图比例向下对齐，不放大小图')">
    {{
      tx(
        '上限 {0} 像素 · 切到分辨率为 {1} px',
        Math.round(value * 1_000_000).toLocaleString(uiLocale()),
        alignedSide(value, fields[resolutionKey]),
      )
    }}
  </small>
</template>
<style scoped>
.mp-limit {
  display: block;
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.mp-limit.warning {
  color: var(--warn);
}
</style>
