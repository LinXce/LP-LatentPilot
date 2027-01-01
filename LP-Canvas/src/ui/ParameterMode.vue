<script setup lang="ts">
import { computed } from 'vue'
import { readonly } from '../flow/editor'
import { fieldsFor, switchDuration, switchSize, switchWarmup, switchMixture } from '../flow/fields'
import { isMixture, shareKey } from '../flow/mixture'
import { durationValue, isDuration, steps } from '../flow/duration'
import { isWarmup, warmupValue, warmupRatio } from '../flow/warmup'
import { unitFor, type UnitKey } from '../flow/parameterUnits'
import { resolutionKey, mpKey, alignedSide, rememberedMP, mpForSide } from '../flow/size'
import type { Block } from '../flow/types'
import ModeButtons from './ModeButtons.vue'

const props = defineProps<{ node: Block; name: string; disabled?: boolean; compact?: boolean }>()
const unit = computed(() => unitFor(props.name)!)
const fields = computed(() => fieldsFor(props.node))
const choices = computed(() =>
  unit.value.keys.map((key, index) => {
    const label = unit.value.names[index]
    const available = !!fields.value[key]
    return {
      key,
      label,
      name: '按' + label + '设置',
      disabled: !available,
      hint: available ? hint(key) : '当前服务不支持此单位',
    }
  }),
)
function select(key: UnitKey) {
  if (isDuration(key)) switchDuration(props.node, key)
  else if (isMixture(key)) switchMixture(props.node, key)
  else if (isWarmup(key)) switchWarmup(props.node, key)
  else switchSize(props.node, key)
}
function hint(key: UnitKey) {
  const active = key === props.name
  const f = fields.value
  if (isMixture(key))
    return key === shareKey ? '多个训练集按正整数份数分配，例如 60、25、15' : '每张图每轮重复指定次数'
  if (isDuration(key)) {
    if (active) return key === steps ? '每次优化器更新计 1 步' : '完整遍历一次训练数据计 1 轮'
    return '切换后使用 ' + durationValue(props.node, key, f) + (key === steps ? ' 步' : ' 轮')
  }
  if (isWarmup(key)) {
    if (active)
      return key === warmupRatio ? '按总步数的比例预热，0.05 表示 5%' : '按优化器更新次数预热，0 关闭'
    const value = warmupValue(props.node, key, f)
    return value
      ? '切换后使用 ' + value + (key === warmupRatio ? ' 的预热比例' : ' 步预热')
      : '切换后填入预热值，0 关闭'
  }
  if (active)
    return key === resolutionKey ? '按参考边长的平方限制像素数' : '直接限制总像素数，1 MP 为 100 万像素'
  if (key === resolutionKey)
    return '切换后向下对齐到 ' + alignedSide(Number(props.node.params[mpKey]), f[key]) + ' px'
  const side = Number(props.node.params[resolutionKey] ?? f[resolutionKey].default)
  return '切换后使用 ' + (rememberedMP(props.node, side, f) ?? mpForSide(side)) + ' MP'
}
</script>
<template>
  <ModeButtons
    :class="unit.id + '-mode'"
    :active="name as UnitKey"
    :title="unit.title"
    :choices="choices"
    :compact="compact"
    :disabled="readonly || disabled"
    @choose="select"
  />
</template>
