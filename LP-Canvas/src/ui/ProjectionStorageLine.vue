<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ArrowRight, Layers } from '@lucide/vue'
import type { ProjectionStorage } from '../flow/checkReport'
import type { Params } from '../flow/types'
const props = defineProps<{ profile: ProjectionStorage; runtime?: Params }>()
function label(entries: Record<string, number>) {
  const all = Object.entries(entries)
  return all.map(([name, count]) => (all.length === 1 ? name : name + ' × ' + count)).join(' + ')
}
const notes = computed(() => {
  const { count, preserved, quantized } = props.profile
  const { runtime, profile } = props
  const loaded = profile.loaded ?? profile.source
  const nf4 = loaded.NF4 ? tx('NF4 每 64 个权重共享一个比例，按投影解码') : ''
  const packed = !loaded.NVFP4
    ? ''
    : runtime?.nvfp4_forward === true
      ? tx('计划使用 NVFP4 补偿前向，输入梯度沿用 BF16')
      : runtime?.compute_mode === 'fast_bf16'
        ? tx('四位权重按投影解码，使用 BF16 加速')
        : tx('四位权重按投影解码，可选 BF16 加速')
  const fp8 = Object.keys(loaded).some((key) => key.startsWith('FP8'))
    ? runtime?.fp8_gemm === 'full'
      ? tx('计划使用 FP8 前向与输入梯度')
      : runtime?.fp8_gemm === 'forward'
        ? tx('计划使用 FP8 前向，输入梯度沿用 BF16')
        : ''
    : ''
  const grouped = !Object.keys(loaded).some((key) => /^W[46]A8( ConvRot)?$/.test(key))
    ? ''
    : runtime?.grouped_gemm === 'full'
      ? tx('分组权重计划使用 INT8 前向与输入梯度')
      : runtime?.grouped_gemm === 'forward'
        ? tx('分组权重计划使用 INT8 前向，输入梯度沿用 BF16')
        : ''
  if (quantized === undefined)
    return [tx('{0} 个投影', count), packed, nf4, fp8, grouped].filter(Boolean).join(' · ')
  return [
    quantized ? tx('{0} 个加载时量化', quantized) : '',
    preserved ? (preserved === count ? tx('全部保留原编码') : tx('{0} 个保留原编码', preserved)) : '',
    !quantized && !preserved ? tx('未启用量化') : '',
    packed,
    nf4,
    fp8,
    grouped,
  ]
    .filter(Boolean)
    .join(' · ')
})
</script>
<template>
  <div
    class="projection-storage"
    :aria-label="tx('底模投影精度')"
    :title="tx('统计训练主干的投影权重。加载时转换不会改写磁盘底模和文本编码器。')"
  >
    <Layers :size="14" aria-hidden="true" />
    <span>
      {{ tx('底模文件') }}
      <b>{{ label(profile.source) }}</b>
    </span>
    <template v-if="profile.loaded">
      <ArrowRight :size="14" aria-hidden="true" />
      <span>
        {{ tx('加载后') }}
        <b>{{ label(profile.loaded) }}</b>
      </span>
    </template>
    <small>{{ notes }}</small>
    <span
      v-if="profile.text_source"
      class="text-weights"
      :title="tx('按文本编码器文件中各层的二维投影统计，不含词嵌入和输出头。')"
    >
      {{ tx('文本编码器') }}
      <b>{{ label(profile.text_source) }}</b>
    </span>
  </div>
</template>
<style scoped>
.text-weights {
  flex-basis: 100%;
  padding-left: 23px;
  overflow-wrap: anywhere;
}
.projection-storage {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px 9px;
  min-width: 0;
  font-size: 13px;
  line-height: 1.6;
  color: var(--sub);
}
.projection-storage svg {
  flex: none;
  color: var(--a);
}
.projection-storage b {
  font-weight: 600;
  color: var(--fg);
}
.projection-storage small {
  color: var(--sub);
  font-size: 12px;
}
</style>
