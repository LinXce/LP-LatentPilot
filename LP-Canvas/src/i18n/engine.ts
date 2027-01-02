import { tx, uiLocale, type Messages } from './core.ts'

// API v1 also returns plain sentences. Match only complete, known diagnostic
// formats on display. Do not search/replace inside paths, prompts or raw logs.
type Pattern = { source: string; parts: string[] }
let patterns: Map<string, Pattern[]> | undefined
let sources: Messages[] = []

export function useDiagnostics(...domains: Messages[]) {
  sources = domains
  patterns = undefined
}

function indexFormats() {
  const all = sources
    .flatMap((domain) => Object.keys(domain))
    .filter((source) => source.includes('{0}'))
    .map((source) => ({ source, parts: source.split(/\{\d+\}/) }))
    .sort((a, b) => b.source.length - a.source.length)
  // Index the known templates only. Never cache a log message, path or prompt.
  // Leading placeholders can match any initial and retain their original priority.
  const groups = new Map<string, Pattern[]>()
  groups.set(
    '',
    all.filter(({ parts }) => !parts[0]),
  )
  for (const { parts } of all) {
    const initial = parts[0][0]
    if (initial && !groups.has(initial))
      groups.set(
        initial,
        all.filter((p) => !p.parts[0] || p.parts[0][0] === initial),
      )
  }
  return groups
}

// Literal delimiters keep matching linear even for large untrusted messages.
// Unknown formats, including future service versions, remain readable verbatim.
function fields(input: string, parts: string[]) {
  if (!input.startsWith(parts[0]) || !input.endsWith(parts.at(-1)!)) return
  const args: string[] = []
  let pos = parts[0].length
  for (let i = 1; i < parts.length; i++) {
    const end = i === parts.length - 1 ? input.length - parts[i].length : input.indexOf(parts[i], pos)
    if (end < pos) return
    args.push(input.slice(pos, end))
    pos = end + parts[i].length
  }
  return args
}

export function engineMessage(input: string, depth = 0): string {
  if (uiLocale() === 'zh-CN' || !input || !/[\u3400-\u9fff]/.test(input)) return input
  const direct = tx(input)
  if (direct !== input || input.length > 8192 || depth > 3) return direct
  const groups = (patterns ??= indexFormats())
  for (const { source, parts } of groups.get(input[0]) ?? groups.get('')!) {
    const args = fields(input, parts)
    if (!args) continue
    // Only these argument positions contain a second diagnostic or a
    // catalog term. All other values are opaque, including file names.
    if (
      [
        '数据集 {0} · {1}',
        '第 {0} 项未通过，整批未入队。{1}',
        'training.stages 第 {0} 段 {1}',
        'data.stages 第 {0} 段 {1}',
        'lora.groups 第 {0} 组 {1}',
      ].includes(source)
    )
      args[1] = engineMessage(args[1], depth + 1)
    if (['检查失败 {0}', '导入失败 {0}'].includes(source)) args[0] = engineMessage(args[0], depth + 1)
    if (['请连接{0}', '请选择{0}节点', '每个训练任务只能连接一个「{0}」'].includes(source))
      args[0] = tx(args[0])
    if (source === '「{0}」端口必须连接到「{1}」') return tx(source, tx(args[0]), tx(args[1]))
    if (source.startsWith('Slider LoRA 有 {0} 张图片未配对')) args[1] = tx(args[1])
    if (source === '动态激活缓存切换到「{0}」，{1}，调整前设备可用 {2} GiB') {
      const counts = /^(.+)，当前 (\d+) 个块使用梯度检查点$/.exec(args[1])
      args[0] = tx(args[0])
      args[1] = counts ? tx(counts[1]) + tx('，当前 {0} 个块使用梯度检查点', counts[2]) : tx(args[1])
    }
    if (source === '{0} 块冻结投影{1}，{2} MiB') args[1] = tx(args[1])
    if (source.startsWith('{0}已开启（{1}），通常每')) {
      args[0] = args[0]
        .split('、')
        .map((s) => tx(s))
        .join(', ')
      args[1] = tx(args[1])
      args[3] = tx(args[3])
    }
    if (source.startsWith('{0} · 同类批次实测，初始 ')) {
      args[0] = tx(args[0])
      const suffix = ['，保持缩减档', '，显存允许时恢复初始档'].find((s) => args[4].endsWith(s))
      if (suffix) args[4] = args[4].slice(0, -suffix.length) + tx(suffix)
    }
    return tx(source, ...args)
  }
  return input
}
