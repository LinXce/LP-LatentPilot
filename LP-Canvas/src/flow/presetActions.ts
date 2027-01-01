import { computed, shallowRef } from 'vue'
import { online, snapshot } from '../client'
import { doc, edit, selected, selectionEdge, readonly } from './editor'
import { parameterRows, parameterSlot } from './parameterRows'
import { toggleBundle } from './subflows'
import type { Block } from './types'

export type PresetMode = 'save' | 'wrap' | 'apply' | 'insert'
export interface PresetRequest {
  mode: PresetMode
  ids: string[]
  page: string
  revision: number
}
export const presetRequest = shallowRef<PresetRequest>()
export const canUsePresets = computed(
  () => online.value && snapshot.value.capabilities.features.includes('node_presets'),
)
export function openPresets(mode: PresetMode, ids = selected.value) {
  if (readonly.value) return
  presetRequest.value = { mode, ids: [...ids], page: doc.value.id, revision: doc.value.revision }
}
export function setCompact(group: string, compact: boolean) {
  if (readonly.value) return
  const nodes = toggleBundle(doc.value.nodes, group, compact)
  if (edit({ nodes })) {
    selectionEdge.value = ''
    selected.value = nodes.filter((n) => n.group === group).map((n) => n.id)
  }
}
export const selectedBundle = computed(() => {
  if (readonly.value || !selected.value.length) return
  const ids = new Set(selected.value)
  const focus = doc.value.nodes.find((n) => ids.has(n.id))
  if (!focus?.group || !focus.bundle?.compact) return
  const members = doc.value.nodes.filter((n) => n.group === focus.group)
  if (
    members.length < 2 ||
    members.length !== ids.size ||
    members.some((n) => !ids.has(n.id) || !n.bundle?.compact)
  )
    return
  return { name: focus.bundle.name, group: focus.group, nodes: members }
})
export const pinSlot = (key: string) =>
  parameterSlot(key).replace(/^lo(?:ra|kr)\.(rank|alpha)$/, 'adapter.$1')
export function pinnedRows(node: Block) {
  if (!node.bundle?.fields.length) return []
  const slots = new Set(node.bundle.fields.map(pinSlot))
  if (node.kind === 'adapter' && slots.has('lora.dora')) slots.add('components.adapter')
  return parameterRows(node).filter(
    (row) =>
      slots.has(pinSlot(row.key)) ||
      (row.interval && (slots.has(row.interval.steps) || slots.has(row.interval.epochs))),
  )
}
