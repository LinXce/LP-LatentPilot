// Keep this module free of Vue and editor catalogs. The small monitor shares
// the formatter but only installs messages that it actually uses.
export type Locale = 'zh-CN' | 'en'
export type Messages = Readonly<Record<string, string>>
export const localeKey = 'lp.canvas.language'
// Read once, before the reactive editor/monitor changes <html lang>.
const initial: Locale =
  typeof document !== 'undefined' && document.documentElement?.lang === 'en' ? 'en' : 'zh-CN'
export const readLocale = (value: string | null): Locale =>
  value === 'en' || value === 'zh-CN' ? value : initial

let language = (): Locale => 'zh-CN'
let english: Messages = {}

// Reading the locale inside tx() lets Vue track only views that display a
// message. The server catalog, workflow values and user text stay untouched.
export function useMessages(read: () => Locale, messages: Messages) {
  language = read
  english = messages
}
// For synchronous rendering in tools. Restore the caller's locale even if
// catalog validation aborts partway through a handbook.
export function withMessages<T>(locale: Locale, messages: Messages, render: () => T) {
  const previous = language
  const previousMessages = english
  try {
    useMessages(() => locale, messages)
    return render()
  } finally {
    useMessages(previous, previousMessages)
  }
}

export function uiLocale() {
  return language() === 'en' ? 'en-US' : 'zh-CN'
}

export function dateFormatter(options: Intl.DateTimeFormatOptions) {
  const formats = new Map<string, Intl.DateTimeFormat>()
  return {
    format(value: Date | number) {
      const locale = uiLocale()
      let formatter = formats.get(locale)
      if (!formatter) {
        formatter = new Intl.DateTimeFormat(locale, options)
        formats.set(locale, formatter)
      }
      return formatter.format(value)
    },
  }
}

// Apply number agreement to the message itself, before inserting user data.
const count =
  /\{(\d+)\} (steps|epochs|items|images|nodes|links|seconds|projections|files|layers|parameters|times|samples|batches|jobs|branches|targets|pairs|datasets|characters|exposures|buckets|tasks|blocks|folders|minutes|stages|cycles|pixels|groups|days|updates|threads|tokens|workflows|prompts|tensors|paths|resources|models|entries|differences|favorites|records|runs|dimensions|states|checkpoints|rows|SMs|microbatches|transfers|calls|checks|evictions|predictions|changes|adapters|strengths|events)\b/g
function singular(noun: string) {
  if (noun === 'entries') return 'entry'
  return noun.endsWith('ches') ? noun.slice(0, -2) : noun.slice(0, -1)
}

export function tx(source: string, ...values: unknown[]): string {
  const translated = language() === 'en' && Object.hasOwn(english, source)
  let template = translated ? english[source] : source
  if (!values.length) return template
  if (translated && values.some((v) => v === 1 || v === '1')) {
    template = template.replace(count, (all, i, noun) =>
      values[i] === 1 || values[i] === '1' ? '{' + i + '} ' + singular(noun) : all,
    )
  }
  // Treat interpolated data as opaque, even for braces and '$' in file names.
  return template.replace(/\{(\d+)\}/g, (slot, i) =>
    Number(i) < values.length ? String(values[Number(i)] ?? '') : slot,
  )
}

export function closeLabel() {
  return language() === 'en' ? 'Close' : '关闭'
}

// Module-level dictionaries can outlive a language switch. Keep their keys
// (status IDs, parameter names, etc.) stable and resolve labels on access.
export function messageMap<K extends string>(labels: Record<K, string>): Readonly<Record<K, string>> {
  const messages = {} as Record<K, string>
  for (const key of Object.keys(labels) as K[]) {
    const source = labels[key]
    Object.defineProperty(messages, key, { enumerable: true, get: () => tx(source) })
  }
  return messages
}
