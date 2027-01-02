import {
  computed,
  onBeforeUnmount,
  onMounted,
  provide,
  shallowRef,
  type InjectionKey,
  type ComputedRef,
} from 'vue'
import { navFolded, preference } from '../theme'
import { library, inspector, parameterMode } from '../flow/editor'
import { paneLayout, type Pane } from './paneLayout'

export const paneSizing: InjectionKey<{
  layout: ComputedRef<ReturnType<typeof paneLayout>>
  preview: (pane: Pane, width?: number) => void
  save: (pane: Pane, width: number) => void
}> = Symbol('paneSizing')

function widthSetting(pane: Pane) {
  return preference(pane + '-width', (raw) => Number(raw) || 0)
}
const settings = {
  menu: widthSetting('menu'),
  library: widthSetting('library'),
  inspector: widthSetting('inspector'),
}

export function usePaneWidths() {
  const viewport = shallowRef(innerWidth)
  // Close panes only when crossing into a narrower layout. Further resizing
  // must not undo a manual reopen, nor overwrite the user's saved widths.
  function adapt() {
    // A hidden or captured WebView can briefly report a 0×0 or 1×1 surface.
    // No narrow layout was shown to the user, so preserve both open panes.
    if (innerWidth <= 1 || innerHeight <= 1) return
    if (innerWidth < 1160 && viewport.value >= 1160) library.value = false
    if (innerWidth < 900 && viewport.value >= 900) inspector.value = false
    viewport.value = innerWidth
  }
  onMounted(() => window.addEventListener('resize', adapt))
  onBeforeUnmount(() => window.removeEventListener('resize', adapt))
  const drag = shallowRef<{ pane: Pane; width: number }>()
  const width = (pane: Pane) => (drag.value?.pane === pane ? drag.value.width : settings[pane][0].value)
  const layout = computed(() =>
    paneLayout(
      viewport.value,
      { menu: width('menu'), library: width('library'), inspector: width('inspector') },
      {
        menu: !navFolded.value,
        library: library.value && !parameterMode.value,
        inspector: inspector.value && !parameterMode.value,
      },
    ),
  )
  provide(paneSizing, {
    layout,
    preview(pane, value) {
      drag.value = value === undefined ? undefined : { pane, width: value }
    },
    save(pane, value) {
      settings[pane][1](value)
    },
  })
  return computed(() => ({
    '--rail-wide': layout.value.menu.width + 'px',
    '--library-width': layout.value.library.width + 'px',
    '--inspector-width': layout.value.inspector.width + 'px',
    '--rail-duration': drag.value?.pane === 'menu' ? '0s' : undefined,
  }))
}
