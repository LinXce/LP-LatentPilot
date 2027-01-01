import { computed } from 'vue'
import { classic, font, theme } from '../theme'

// The theme module updates both document properties synchronously. Resolve
// CSS values only when a canvas actually needs them, never per node or pan.
export const canvasPalette = computed(() => {
  void theme.value
  void font.value
  const root = getComputedStyle(document.documentElement)
  const read = (name: string) => root.getPropertyValue('--' + name).trim()
  return {
    classic: classic.value,
    font: root.fontFamily,
    surface: read('surface'),
    text: read('fg'),
    border: read('border'),
    accent: read('a'),
    active: read('selection-bg'),
    selectedText: read('selection-fg'),
    warning: read('warn'),
  }
})
