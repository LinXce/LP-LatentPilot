<script setup lang="ts">
import { tx, uiLocale } from '../i18n/core.ts'
import { computed } from 'vue'
import { readonly } from '../flow/editor'
import {
  fieldsFor,
  switchDuration,
  switchSize,
  switchWarmup,
  switchMixture,
  switchStageUnit,
} from '../flow/fields'
import { isStageEnd } from '../flow/dataStageUnits'
import { isMixture, shareKey } from '../flow/mixture'
import { durationValue, isDuration, steps } from '../flow/duration'
import { isWarmup, warmupValue, warmupRatio } from '../flow/warmup'
import { unitFor, type UnitKey } from '../flow/parameterUnits'
import { resolutionKey, mpKey, multiKey, sizeChange } from '../flow/size'
import type { Block } from '../flow/types'
import ModeButtons from './ModeButtons.vue'

const props = defineProps<{ node: Block; name: string; disabled?: boolean; compact?: boolean }>()
const unit = computed(() => unitFor(props.name)!)
const fields = computed(() => fieldsFor(props.node))
const choices = computed(() =>
  unit.value.keys.map((key, index) => {
    const label = tx(unit.value.names[index])
    const available = !!fields.value[key]
    const short = props.compact || uiLocale() === 'en-US'
    return {
      key,
      label: short && key === multiKey ? tx('多档') : short && key === resolutionKey ? tx('边长') : label,
      name: tx('按{0}设置', label),
      disabled: !available,
      hint: available ? hint(key) : tx('当前服务不支持此单位'),
    }
  }),
)
function select(key: UnitKey) {
  if (isStageEnd(key)) switchStageUnit(props.node, key)
  else if (isDuration(key)) switchDuration(props.node, key)
  else if (isMixture(key)) switchMixture(props.node, key)
  else if (isWarmup(key)) switchWarmup(props.node, key)
  else switchSize(props.node, key)
}
function hint(key: UnitKey) {
  const active = key === props.name
  const f = fields.value
  if (isStageEnd(key)) return tx('切换整条数据集排布，步数与轮次分别记忆。')
  if (isMixture(key))
    return key === shareKey
      ? tx('多个训练集按正整数份数分配，例如 60、25、15')
      : tx('每张图每轮重复指定次数')
  if (isDuration(key)) {
    if (active) return key === steps ? tx('每次优化器更新计 1 步') : tx('完整遍历一次训练数据计 1 轮')
    return tx('切换后使用 {0}{1}', durationValue(props.node, key, f), key === steps ? tx(' 步') : tx(' 轮'))
  }
  if (isWarmup(key)) {
    if (active)
      return key === warmupRatio
        ? tx('按总步数的比例预热，0.05 表示 5%')
        : tx('按优化器更新次数预热，0 关闭')
    const value = warmupValue(props.node, key, f)
    return value
      ? tx('切换后使用 {0}{1}', value, key === warmupRatio ? tx(' 的预热比例') : tx(' 步预热'))
      : tx('切换后填入预热值，0 关闭')
  }
  if (key === multiKey) return tx('每张训练图按多档处理，相同尺寸只用一次')
  if (active)
    return key === resolutionKey
      ? tx('按参考边长的平方限制像素数')
      : tx('直接限制总像素数，1 MP 为 100 万像素')
  try {
    const value = sizeChange(props.node, key, f).params[key]
    return key === mpKey ? tx('切换后使用 {0} MP', value) : tx('切换后使用 {0} px', value)
  } catch {
    return tx('请先修正数据集处理的尺寸设置')
  }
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
