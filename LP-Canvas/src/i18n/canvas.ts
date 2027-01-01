import { watch } from 'vue'
import { preference } from '../theme.ts'
import { readLocale, tx } from './core.ts'
import { useEnglish } from './english.ts'

export const [language, setLanguage] = preference('language', readLocale)
useEnglish(() => language.value)

if (typeof document !== 'undefined') {
  watch(
    language,
    (value) => {
      document.documentElement.lang = value
      document.title = 'LP-LatentPilot · ' + tx('训练工作流')
    },
    { immediate: true, flush: 'sync' },
  )
}
