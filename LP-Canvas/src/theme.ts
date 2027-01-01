import { computed, shallowRef, watch } from 'vue'
import { readDesign } from './design.ts'
import { fontChoice, type FontId } from './fonts.ts'

type Mode = 'light' | 'dark' | 'system'
export const temporaryPreferences = shallowRef(false)

export function preference<T extends string | boolean | number>(
  name: string,
  decode: (raw: string | null) => T,
) {
  const key = 'lp.canvas.' + name
  let raw: string | null = null
  try {
    raw = localStorage.getItem(key)
  } catch {
    // Offline and private contexts may disallow browser storage.
    temporaryPreferences.value = true
  }
  const value = shallowRef<T>(decode(raw))
  if (typeof window !== 'undefined') {
    window.addEventListener('storage', (e) => {
      if (e.key === key || e.key === null) value.value = decode(e.newValue)
    })
  }
  function set(next: T) {
    value.value = next
    try {
      localStorage.setItem(key, String(next))
    } catch {
      temporaryPreferences.value = true
    }
  }
  return [value, set] as const
}

// Visual style and color scheme are independent local preferences.
export const [design, setDesign] = preference('design', readDesign)
export const classic = computed(() => design.value === 'classic')
export const [appearance, setTheme] = preference<Mode>('theme', (raw) =>
  raw === 'dark' || raw === 'system' ? raw : 'light',
)
export const [navFolded, setNavFolded] = preference('nav-folded', (raw) => raw === 'true')
export const [grid, setGrid] = preference('grid', (raw) => raw !== 'false')
export const [minimap, setMinimap] = preference('minimap', (raw) => raw !== 'false')
export const [font, setFont] = preference<FontId>('font', (raw) => fontChoice(raw).id)
export const [folds, setFolds] = preference('inspector-folds', (raw) => raw ?? '')
export function rememberDetails(key: string, show: boolean) {
  const keys = folds.value.split('\n').filter((item) => item && item !== key)
  if (!show) keys.push(key)
  setFolds(keys.slice(-512).join('\n'))
}

const reduce = typeof matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : undefined
export const motion = shallowRef(!reduce?.matches)
reduce?.addEventListener('change', (event) => {
  motion.value = !event.matches
})

const system = typeof matchMedia === 'function' ? matchMedia('(prefers-color-scheme: dark)') : undefined
const dark = shallowRef(system?.matches ?? false)
system?.addEventListener('change', (e) => (dark.value = e.matches))
export const theme = computed(() =>
  appearance.value === 'system' ? (dark.value ? 'dark' : 'light') : appearance.value,
)
if (typeof document !== 'undefined') {
  watch(
    design,
    (id) => {
      document.documentElement.dataset.design = id
    },
    { immediate: true, flush: 'sync' },
  )
  watch(
    font,
    (id) => {
      document.documentElement.style.setProperty('--preferred-font', fontChoice(id).family)
    },
    { immediate: true, flush: 'sync' },
  )
  watch(
    theme,
    (mode) => {
      document.documentElement.dataset.theme = mode
    },
    { immediate: true, flush: 'sync' },
  )
}
