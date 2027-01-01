import { tx } from '../i18n/core.ts'
import { computed, type Ref } from 'vue'
import { preference } from '../theme'
import type { Kind } from './state'

export const libraryPageSize = 50
export const criteria = [
  {
    field: 'updated',
    get label() {
      return tx('更新时间')
    },
  },
  {
    field: 'accessed',
    get label() {
      return tx('访问时间')
    },
  },
  {
    field: 'name',
    get label() {
      return tx('首字母')
    },
  },
] as const
export type SortField = (typeof criteria)[number]['field']
export type SortOrder = `${SortField}:${'asc' | 'desc'}`
const defaultOrder: SortOrder = 'updated:desc'
export function decodeOrder(raw: string | null): SortOrder {
  return raw && /^(updated|accessed|name):(asc|desc)$/.test(raw) ? (raw as SortOrder) : defaultOrder
}
export function nextOrder(current: SortOrder, field: SortField): SortOrder {
  const descending = current.startsWith(field + ':') ? current.endsWith(':asc') : field !== 'name'
  return `${field}:${descending ? 'desc' : 'asc'}`
}

const preferences = {
  model: preference('library.order.model', decodeOrder),
  dataset: preference('library.order.dataset', decodeOrder),
  workflow: preference('library.order.workflow', decodeOrder),
}

export function useLibraryOrder(kind: Ref<Kind>, enabled: Ref<boolean>) {
  const order = computed(() => (enabled.value ? preferences[kind.value][0].value : defaultOrder))
  const sortBy = (field: SortField) => {
    if (enabled.value) preferences[kind.value][1](nextOrder(order.value, field))
  }
  return { order, sortBy }
}
