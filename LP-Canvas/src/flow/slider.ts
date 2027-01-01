import { tx } from '../i18n/core.ts'
import type { Params } from './types.ts'

export const sliderMode = 'data.slider_mode'
export const sliderTarget = 'data.slider_target'
export const pairedFields = ['data.slider_negative_dir', 'data.slider_positive_dir']
export const textFields = ['data.slider_negative', 'data.slider_positive']
export const textOptions = [...textFields, 'data.slider_guidance', 'data.slider_steps']
export const sliderDependents = [...pairedFields, ...textOptions]
export const sliderDefault = 'paired'
export const sliderChoices = [
  {
    key: sliderDefault,
    get label() {
      return tx('配对图片')
    },
    get hint() {
      return tx('用两个目录中同名、同尺寸的图片学习变化')
    },
  },
  {
    key: 'text',
    get label() {
      return tx('文本方向')
    },
    get hint() {
      return tx('只需中性、负向和正向提示词，使用底模生成训练目标')
    },
  },
] as const
export const isTextSlider = (values: Params) => values[sliderMode] === 'text'
export function sliderKeys(values: Params) {
  return isTextSlider(values)
    ? [sliderMode, sliderTarget, ...textFields]
    : [sliderMode, ...pairedFields, sliderTarget]
}
export function sliderEnabled(key: string, values: Params) {
  if (key === 'data.slider_protect_weight') return !!String(values['data.slider_protect'] ?? '').trim()
  if (pairedFields.includes(key)) return !isTextSlider(values)
  if (textOptions.includes(key)) return isTextSlider(values)
  return true
}
export function sliderIssues(values: Params) {
  const items: { field: string; message: string }[] = []
  const text = isTextSlider(values)
  const [minus, plus] = text ? textFields : pairedFields
  const value = (key: string) => String(values[key] ?? '').trim()
  if (!sliderChoices.some((mode) => mode.key === values[sliderMode]))
    items.push({ field: sliderMode, message: tx('请选择配对图片或文本方向') })
  if (text && !value(sliderTarget))
    items.push({ field: sliderTarget, message: tx('填写不含方向词的中性描述') })
  if (!value(minus))
    items.push({ field: minus, message: text ? tx('填写负向提示词') : tx('选择负向图片目录') })
  if (!value(plus))
    items.push({ field: plus, message: text ? tx('填写正向提示词') : tx('选择正向图片目录') })
  if (value(minus) && value(minus) === value(plus))
    items.push({ field: plus, message: text ? tx('两端提示词不能相同') : tx('请选择两个不同的图片目录') })
  const protect = value('data.slider_protect')
  if (text && protect && [value(minus), value(plus)].includes(protect))
    items.push({ field: 'data.slider_protect', message: tx('保护词不能与任意一端的提示词相同') })
  return items
}
export function swapSlider(values: Params) {
  const next = { ...values }
  const [minus, plus] = isTextSlider(values) ? textFields : pairedFields
  for (const [dest, src] of [
    [minus, plus],
    [plus, minus],
  ]) {
    if (Object.hasOwn(values, src)) next[dest] = values[src]
    else delete next[dest]
  }
  return next
}
