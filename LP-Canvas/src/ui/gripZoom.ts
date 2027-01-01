import { computed, provide, type InjectionKey, type ComputedRef } from 'vue'

export const gripZoom: InjectionKey<ComputedRef<number>> = Symbol('gripZoom')

// Only the handles need the reciprocal scale. Publishing a CSS custom property
// on the surface made every card, field and socket inherit each change.
export function provideGripZoom(getZoom: () => number) {
  provide(
    gripZoom,
    computed(() => Math.round(8 / Math.max(0.29, getZoom())) / 8),
  )
}
