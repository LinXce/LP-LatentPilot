<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { bytes } from '../format'
import type { Check } from '../flow/checkReport'

const props = defineProps<{ progress?: Check['progress'] }>()
// Byte counts span all shards. Older engines only send updates between files.
const fraction = computed(() => {
  const p = props.progress
  if (!p || !Number.isFinite(p.bytes) || !Number.isFinite(p.total) || p.total <= 0) return
  return Math.min(1, Math.max(0, p.bytes / p.total))
})
</script>
<template>
  <p class="check-progress-info">
    <span :class="{ reserved: fraction != null }">
      {{ tx('只读扫描图像、文本标签和模型。首次校验需要读取完整权重文件。') }}
    </span>
    <span v-if="progress && fraction != null" class="reading">
      <span :title="progress.file">{{ progress.file }}</span>
      <span>{{ tx('已读取 {0} / {1}', bytes(progress.bytes), bytes(progress.total)) }}</span>
    </span>
  </p>
  <div
    class="check-progress"
    role="progressbar"
    :aria-label="tx('本地文件校验进度')"
    :aria-valuenow="fraction == null ? undefined : Math.floor(fraction * 100)"
    :class="{ scanning: fraction == null }"
  >
    <i :style="{ transform: 'scaleX(' + (fraction ?? 0) + ')' }" />
  </div>
</template>
<style scoped>
/* Share the same row so a file name or the first byte count cannot move the bar. */
.check-progress-info {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
}
.check-progress-info > span {
  grid-area: 1 / 1;
  align-self: center;
}
.reserved {
  visibility: hidden;
}
.reading {
  display: flex;
  gap: 12px;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.reading > :first-child {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
}
.check-progress {
  position: relative;
  overflow: hidden;
  height: 7px;
  margin: 16px 0 6px;
  background: var(--line);
}
.check-progress i,
.scanning::after {
  display: block;
  height: 100%;
  background: var(--a);
}
.check-progress i {
  transform-origin: left;
  transition: transform 0.48s linear;
}
.scanning::after {
  content: '';
  position: absolute;
  inset: 0 auto 0 0;
  width: 25%;
  transform: translateX(150%);
  animation: scan 1.35s ease-in-out infinite alternate;
}
@keyframes scan {
  from {
    transform: translateX(0);
  }
  to {
    transform: translateX(300%);
  }
}
</style>
