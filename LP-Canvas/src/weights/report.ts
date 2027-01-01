import { messageMap } from '../i18n/core.ts'
import type { Layer, WeightReport } from './state'
export const formatName: Record<string, string> = messageMap({
  engine: 'LP-Trainer · 原生层名',
  comfy: 'ComfyUI · diffusion_model',
  unet: '扁平层名 · lora_unet',
})
export const precision: Record<string, string> = { F32: 'FP32', BF16: 'BF16', F16: 'FP16', F64: 'FP64' }
export const statusName: Record<WeightReport['status'], string> = messageMap({
  match: '投影结构匹配',
  review: '需要核对',
  incompatible: '结构不兼容',
  unknown: '未能确认结构',
})

export function weightStem(value: string) {
  return value
    .trim()
    .replace(/(?:\.safetensors)+$/i, '')
    .trimEnd()
}
export function needsReview(layer: Pick<Layer, 'issues' | 'comfy' | 'alpha'>) {
  return layer.issues.length > 0 || !layer.comfy || layer.alpha === null
}
