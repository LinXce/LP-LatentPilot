import { tx, messageMap } from '../i18n/core.ts'
import { roots } from '../client'
export const roles: Record<string, string> = messageMap({
  models: '模型',
  data: '数据集',
  cache: '缓存',
  output: '训练输出',
  restore: '恢复来源',
  imports: '配置文件',
})
export function roleFor(key: string) {
  if (key.startsWith('lora.channel_')) return 'models'
  if (key.endsWith('.cache_dir')) return 'cache'
  const [group] = key.split('.')
  return group === 'model' ? 'models' : group === 'resume' ? 'restore' : group
}
// Locations keep their identity across UI language changes. Resolve moved
// roots before formatting their status for display.
function locate(ref: string, depth = 0): { path: string; available: boolean } | undefined {
  const [base, ...rest] = ref.split('/')
  const entry = roots.value.find((r) => r.ref === base)
  if (!entry) return
  const moved = entry.relocated?.[rest.join('/')]
  if (moved && typeof moved === 'string' && depth < 64) return locate(moved, depth + 1)
  return {
    available: entry.available,
    path: [entry.path, ...rest].join(entry.path.includes('\\') ? '\\' : '/'),
  }
}

export function describeLocation(ref: string) {
  const location = locate(ref)
  if (!location) {
    const path = ref.startsWith('@unbound/')
      ? tx('未绑定 · 请选择本机路径')
      : ref
        ? tx('未绑定 · {0}', ref)
        : ''
    return { path, unbound: Boolean(ref) }
  }
  const path = (location.available ? '' : tx('已丢失 · ')) + location.path
  return { path, unbound: false }
}

export function resolved(value: string) {
  return describeLocation(value).path
}

export function directoryId(ref: string) {
  const path = locate(ref)?.path ?? ref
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
