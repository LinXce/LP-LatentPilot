import { computed, provide, shallowRef, type InjectionKey, type ComputedRef, type Ref } from 'vue'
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

export function usePaneWidths(viewport: Ref<number>) {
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
