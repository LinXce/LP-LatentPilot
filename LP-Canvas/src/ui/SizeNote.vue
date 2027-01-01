<script setup lang="ts">
import { computed } from 'vue'
import { fieldsFor } from '../flow/fields'
import {
  alignedSide,
  mpKey,
  mpUpgrade,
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
  <small v-if="!mp" class="mp-limit" title="像素上限为参考边长的平方，实际尺寸以预览分桶为准">
    像素上限 ≈ {{ megapixels(value) }}
    <template v-if="remembered && remembered !== mpForSide(value)">
      · 切回 MP 恢复 {{ remembered }}
    </template>
  </small>
  <small v-else-if="fields[mpKey]?.editorOnly" class="mp-limit warning">{{ mpUpgrade }}</small>
  <small v-else class="mp-limit" title="分桶根据原图比例向下对齐，不放大小图">
    上限 {{ Math.round(value * 1_000_000).toLocaleString('zh-CN') }} 像素 · 切到分辨率为
    {{ alignedSide(value, fields[resolutionKey]) }} px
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
