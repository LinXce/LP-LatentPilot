import { roots } from '../client'
export const roles: Record<string, string> = {
  models: '模型',
  data: '数据集',
  cache: '缓存',
  output: '训练输出',
  restore: '恢复来源',
  imports: '配置文件',
}
export function roleFor(key: string) {
  if (key.startsWith('lora.channel_')) return 'models'
  if (key.endsWith('.cache_dir')) return 'cache'
  const [group] = key.split('.')
  return group === 'model' ? 'models' : group === 'resume' ? 'restore' : group
}
export function resolved(value: string, depth = 0): string {
  if (value.startsWith('@unbound/')) return '未绑定 · 请选择本机路径'
  const [base, ...rest] = value.split('/')
  const entry = roots.value.find((r) => r.ref === base)
  if (!entry) return value ? '未绑定 · ' + value : ''
  const moved = entry.relocated?.[rest.join('/')]
  if (moved && typeof moved === 'string' && depth < 64) return resolved(moved, depth + 1)
  return (
    (entry.available ? '' : '已丢失 · ') +
    [entry.path, ...rest].join(entry.path.includes('\\') ? '\\' : '/')
  )
}
export function directoryId(ref: string) {
  const path = resolved(ref)
  return path.includes('\\') ? path.replaceAll('\\', '/').replace(/\/+$/, '').toLowerCase() : path
}
export function suffix(key: string) {
  if (
    [
      'model.transformer',
      'model.vae',
      'model.text_encoder',
      'resume.weights',
      'lora.channel_stats',
      'lora.channel_mean',
    ].includes(key)
  )
    return '.safetensors'
  return key === 'data.tag_csv' ? '.csv' : ''
}
export function acceptsDirectory(key: string) {
  return !['data.tag_csv', 'resume.weights', 'lora.channel_stats', 'lora.channel_mean'].includes(key)
}
