import { computed, shallowRef, watch, type Ref } from 'vue'
import { preference } from '../theme'

const [height, save] = preference('monitor-height', (raw) => Number(raw) || 0)

export function useMonitorHeight(element: Ref<HTMLElement | undefined>) {
  const drag = shallowRef<number>()
  const measured = shallowRef(0)
  const available = shallowRef(0)
  const stacked = shallowRef(false)
  const automatic = computed(() => drag.value === undefined && !height.value)
  // Home or double-click removes the inline height before ResizeObserver runs.
  // Read the CSS size once after that patch so the next key uses the visible height.
  watch(
    automatic,
    (reset) => {
      if (reset && element.value) measured.value = element.value.offsetHeight
    },
    { flush: 'post' },
  )
  watch(
    element,
    (panel, _, cleanup) => {
      if (!panel) return
      const deck = panel.parentElement!
      const observe = new ResizeObserver(() => {
        stacked.value = getComputedStyle(panel).gridTemplateRows.split(' ').length > 2
        // Leave the status bar and a strip of the editor accessible.
        available.value = Math.max(0, deck.clientHeight - (panel.nextElementSibling?.clientHeight || 0))
        if (automatic.value) measured.value = panel.offsetHeight
      })
      observe.observe(panel)
      observe.observe(deck)
      cleanup(() => observe.disconnect())
    },
    { flush: 'post' },
  )
  const max = computed(() =>
    Math.max(0, available.value - Math.min(96, Math.floor(available.value * 0.15))),
  )
  const min = computed(() => Math.min(stacked.value ? 284 : 196, max.value))
  const value = computed(() =>
    Math.min(max.value, Math.max(min.value, drag.value ?? (height.value || measured.value))),
  )
  const style = computed(() =>
    max.value
      ? {
          '--monitor-height': automatic.value ? undefined : value.value + 'px',
          '--monitor-max': max.value + 'px',
        }
      : {},
  )
  return { drag, save, min, max, value, style }
}
