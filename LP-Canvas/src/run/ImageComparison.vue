<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref, watch } from 'vue'
const props = defineProps<{
  left: string
  leftLabel: string
  right?: string
  rightLabel?: string
  side?: boolean
}>()
const split = ref(50),
  error = ref(false)
watch(
  () => [props.left, props.right],
  () => {
    split.value = 50
    error.value = false
  },
)
</script>
<template>
  <p v-if="error" class="error" role="alert">{{ tx('样图不存在或校验未通过') }}</p>
  <div class="comparison" :class="{ side: right && side }">
    <img :src="left" :alt="leftLabel" @error="error = true" />
    <template v-if="right">
      <img
        :src="right"
        :alt="rightLabel"
        :style="{ clipPath: side ? 'none' : 'inset(0 0 0 ' + split + '%)' }"
        @error="error = true"
      />
      <i v-if="!side" :style="{ left: split + '%' }"></i>
      <input
        v-if="!side"
        type="range"
        min="0"
        max="100"
        v-model.number="split"
        :aria-label="tx('对比位置')"
      />
    </template>
  </div>
</template>
<style scoped>
.comparison:has(input:focus-visible) {
  outline: 2px solid var(--a);
  outline-offset: 2px;
}
.comparison {
  isolation: isolate;
  position: relative;
  display: grid;
  background: #11141a;
  height: 58dvh;
  grid-template-columns: 1fr;
  overflow: hidden;
}
.comparison img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  min-height: 0;
  min-width: 0;
  grid-area: 1 / 1;
}
.comparison.side {
  grid-template-columns: 1fr 1fr;
  gap: 4px;
}
.side img:last-child {
  grid-column: 2;
}
.comparison i {
  position: absolute;
  top: 0;
  bottom: 0;
  border-left: 2px solid white;
  box-shadow: 0 0 8px #000b;
}
.comparison input[type='range'] {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  margin: 0;
  opacity: 0;
  cursor: ew-resize;
}
</style>
