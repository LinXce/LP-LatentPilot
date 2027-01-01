import data from '../catalog.json' with { type: 'json' }
import type { Snapshot, Socket, Spec } from './types.ts'
import { tx, uiLocale } from '../i18n/core.ts'

export const offline = data as unknown as Snapshot
export const modelKey = 'components.base_model'
export const adapterKey = 'components.adapter'

// Translate metadata once per catalog/language change, never the workflow or
// its literal values. Old and live catalogs keep their own sockets and IDs.
export function displaySpecs(nodes: Record<string, Spec>): Record<string, Spec> {
  if (uiLocale() === 'zh-CN') return nodes
  const socket = (p: Socket) => ({ ...p, label: tx(p.label) })
  return Object.fromEntries(
    Object.entries(nodes).map(([kind, node]) => [
      kind,
      {
        ...node,
        title: tx(node.title),
        inputs: node.inputs.map(socket),
        outputs: node.outputs.map(socket),
      },
    ]),
  )
}
