<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import type { Check } from '../flow/checkReport'
const props = defineProps<{ info: Check }>()
const data = computed(() => props.info.effective?.data)
const paired = computed(() => props.info.dataset?.slider_mode === 'paired')
const strength = computed(() => Number(data.value?.slider_strength ?? 1))
const ends = computed(() => {
  const key = paired.value ? '_dir' : ''
  return [
    ['−' + strength.value, tx('负向'), data.value?.['slider_negative' + key]],
    ['0', tx('中性'), data.value?.slider_target || tx('跟随同名 .txt，缺省为空')],
    ['+' + strength.value, tx('正向'), data.value?.['slider_positive' + key]],
  ]
})
</script>

<template>
  <section v-if="info.dataset" class="slider-summary">
    <h4>Slider LoRA · {{ paired ? tx('配对图片') : tx('文本方向') }}</h4>
    <p v-if="paired">
      {{
        tx(
          '共 {0} 对（{1} 张） · 训练 {2} 对',
          info.dataset.pairs,
          info.dataset.image_files,
          info.dataset.training_pairs,
        )
      }}
      <template v-if="info.dataset.validation_pairs">
        {{
          tx(
            '· 验证 {0} 对，每次取 {1} 对',
            info.dataset.validation_pairs,
            info.dataset.validation_examples,
          )
        }}
      </template>
    </p>
    <p v-else>
      {{
        tx(
          '无需图片 · 底模准备 {0} 步 · 方向倍率 {1} · 每轮更新 {2} 次',
          data?.slider_steps,
          data?.slider_guidance,
          info.plan?.steps_per_epoch ?? info.dataset.training_shapes ?? 1,
        )
      }}
    </p>
    <div v-if="data" class="ends">
      <div v-for="[scale, name, text] of ends" :key="String(name)">
        <b>{{ scale }}</b>
        <strong>{{ name }}</strong>
        <span :title="String(text ?? '')">{{ text }}</span>
      </div>
    </div>
    <p v-if="data?.slider_protect" class="note protection">
      {{
        tx(
          '保护词 × {0} · {1}。每个微批额外执行 1 次底模预测和 2 次带梯度的预测。',
          data.slider_protect_weight,
          data.slider_protect,
        )
      }}
    </p>
    <p class="note">
      {{ tx('每个微批分别计算两个方向的梯度，取平均后按设置累积。用同一份权重调节正负方向。') }}
    </p>
  </section>
</template>

<style scoped>
.slider-summary {
  margin: 14px 0;
}
.slider-summary p {
  margin: 6px 0;
}
.protection {
  overflow-wrap: anywhere;
  max-height: 7em;
  overflow: auto;
}
.ends {
  display: grid;
  gap: 4px;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-menu);
  padding: 9px 12px;
  margin-block: 8px;
}
.ends div {
  display: grid;
  grid-template-columns: minmax(3.2ch, auto) auto 1fr;
  gap: 9px;
  align-items: baseline;
}
.ends b {
  color: var(--a);
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.ends strong {
  color: var(--muted);
  font-weight: 500;
}
.ends span {
  overflow: hidden;
  overflow-wrap: anywhere;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
}
</style>
