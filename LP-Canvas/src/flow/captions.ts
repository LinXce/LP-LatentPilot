import type { Params } from './types.ts'

export const captionDependents = [
  'data.fixed_caption',
  'data.caption_extension',
  'data.prefix',
  'data.suffix',
  'data.flip',
]

export function captionAllowed(key: string, params: Params) {
  const format = params['data.caption_format']
  if (key === 'data.fixed_caption') return format === 'fixed'
  if (key === 'data.caption_extension') return format !== 'fixed'
  return format !== 'layout_json' || !['data.prefix', 'data.suffix', 'data.flip'].includes(key)
}

export function captionHint(mode: string, extension: string) {
  if (mode === 'fixed') return '所有图片共用一条提示词，无需同名文件。'
  if (mode === 'layout_json')
    return '从同名 ' + extension + ' 文件读取布局。为保留空间信息，不使用前后缀和水平翻转。'
  return (
    '读取同名 ' +
    extension +
    ' 文件，' +
    (mode === 'tags' ? '用英文逗号分隔标签。' : '每张图片配一段文字。')
  )
}
