import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { preference } from '../theme'
import { intervalFor } from './intervals'
import { parameterSlot, units } from './parameterUnits'
import { label } from './labels'

// Store only field identities. A mode switch must not freeze the active unit,
// and preferences must never copy model paths, prompts or training values.
export const favoriteKey = (key: string) => intervalFor(key)?.steps ?? parameterSlot(key)
export const favoriteName = (key: string) =>
  intervalFor(key)?.title ??
  units.find((u) => u.key === key)?.label ??
  (key === 'resume.start' ? tx('训练起点') : label(key))

const [saved, save] = preference('favorite-fields.v1', (raw) => raw ?? '')
export function favoriteOrder(raw: string) {
  return [
    ...new Set(
      raw
        .split('\n')
        .filter((s) => /^[a-zA-Z0-9_.-]{1,160}$/.test(s))
        .map(favoriteKey),
    ),
  ]
}
export const favorites = computed(() => favoriteOrder(saved.value))
const keys = computed(() => new Set(favorites.value))
export const isFavorite = (key: string) => keys.value.has(favoriteKey(key))
export function toggleFavorite(key: string) {
  const slot = favoriteKey(key)
  const list = favorites.value
  save((isFavorite(slot) ? list.filter((k) => k !== slot) : [...list, slot]).join('\n'))
}
export function moveFavorite(key: string, delta: number) {
  const list = [...favorites.value]
  const i = list.indexOf(key)
  if (i < 0 || i + delta < 0 || i + delta >= list.length) return
  list.splice(i, 1)
  list.splice(i + delta, 0, key)
  save(list.join('\n'))
}
