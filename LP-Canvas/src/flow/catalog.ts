import data from '../catalog.json' with { type: 'json' }
import type { Capabilities, Catalog, Snapshot, Socket, Spec } from './types.ts'
import { tx, uiLocale } from '../i18n/core.ts'

export const offline = data as unknown as Snapshot
export const modelKey = 'components.base_model'
export const adapterKey = 'components.adapter'

// A matching table is shared read-only with offline editing. Only the engine's
// advertised pairs are active. Older API v1 services have no revision map.
export async function readCatalogs(
  cap: Capabilities,
  bundled: Snapshot,
  read: (path: string) => Promise<Catalog>,
): Promise<Snapshot['catalogs']> {
  const tables = await Promise.all(
    cap.components.compatibility.map(async ({ base_model, adapter }) => {
      const key = base_model + '/' + adapter
      const local = bundled.catalogs[key]
      const revision = cap.catalog_revisions?.[key]
      if (
        revision &&
        revision === bundled.capabilities.catalog_revisions?.[key] &&
        local?.engine_version === cap.engine_version &&
        local.base_model === base_model &&
        local.adapter === adapter
      )
        return [key, local] as const
      const table = await read('/catalog?' + new URLSearchParams({ base_model, adapter }))
      return [key, table] as const
    }),
  )
  return Object.fromEntries(tables)
}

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
