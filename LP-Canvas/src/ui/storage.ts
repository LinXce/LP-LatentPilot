import { messageMap } from '../i18n/core.ts'
export const groups = messageMap({
  latents: '图像编码',
  text: '文本编码',
  mask: '蒙版编码',
  models: '模型缓存',
  private: '任务内缓存',
  checkpoints: '保存点',
  exports: '微调权重',
  samples: '样图',
  other: '其他记录',
})
export const encodings = ['latents', 'text', 'mask'] as const
export const ages = [0, 7, 30, 90] as const
export type Shared = (typeof encodings)[number]
type Size = { bytes: number; files: number }
export interface StorageInfo {
  volume: { total: number; free: number }
  groups: Record<keyof typeof groups, Size>
  skipped: number
  limited: boolean
  active: number
  runs: { id: string; name: string; directory: string; bytes: number; private_bytes: number }[]
}
export type Preview = {
  token: string | null
  items: number
  bytes: number
  skipped: number
  limited: boolean
  ttl: number
}
export type Cleaned = Size & { items: number; skipped: number }
