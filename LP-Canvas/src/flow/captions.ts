import { tx } from '../i18n/core.ts'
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
  if (key === 'data.caption_extension')
    return format !== 'fixed' && format !== 'variants' && format !== 'auto'
  return format !== 'layout_json' || !['data.prefix', 'data.suffix', 'data.flip'].includes(key)
}

export function captionHint(mode: string, extension: string) {
  if (mode === 'auto')
    return tx(
      '逐张按 .txt、.json、.caption 的顺序读取。可混用文本、标签和 MOSS JSON。多长度文本去重后随机取一条，预检可看示例。',
    )
  if (mode === 'fixed') return tx('所有图片共用一条提示词，无需同名文件。')
  if (mode === 'variants')
    return tx('同名 .json 可写 long、medium、short。每次等概率选一条非空文本，重复项只算一次。')
  if (mode === 'layout_json')
    return tx('从同名 {0} 文件读取布局。为保留空间信息，不使用前后缀和水平翻转。', extension)
  return tx(
    '读取同名 {0} 文件，{1}',
    extension,
    mode === 'tags' ? tx('用英文逗号分隔标签。') : tx('每张图片配一段文字。'),
  )
}
