import { ref } from 'vue'

type Mode = 'light' | 'dark'
const storageKey = 'lp.canvas.theme'
function initial(): Mode {
  try {
    return localStorage.getItem(storageKey) === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}
export const theme = ref<Mode>(initial())
if (typeof document !== 'undefined') document.documentElement.dataset.theme = theme.value
export function setTheme(mode: Mode) {
  theme.value = mode
  document.documentElement.dataset.theme = mode
  try {
    localStorage.setItem(storageKey, mode)
  } catch {
    // In private browser contexts the theme can still be changed for this tab.
  }
}
