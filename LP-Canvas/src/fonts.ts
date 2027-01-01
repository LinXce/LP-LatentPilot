// Also used by the standalone monitor, which does not import Vue.
export const fonts = [
  {
    id: 'modern',
    label: '现代 · Noto Sans SC',
    family: 'Inter, "Segoe UI Variable", "Noto Sans SC", "Source Han Sans SC", MiSans',
  },
  { id: 'classic', label: '经典 · 微软雅黑', family: '"Microsoft YaHei UI", "Microsoft YaHei"' },
  { id: 'light', label: '简洁 · 等线', family: '"Segoe UI", DengXian, "PingFang SC"' },
  { id: 'system', label: '系统默认', family: 'system-ui' },
] as const
export type FontId = (typeof fonts)[number]['id']

export function fontChoice(id: string | null) {
  return fonts.find((face) => face.id === id) ?? fonts[0]
}
