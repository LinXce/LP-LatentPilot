import { tx } from './i18n/core.ts'
import { computed, ref, shallowRef } from 'vue'
import { displaySpecs, offline, readCatalogs } from './flow/catalog'
import { alignDataNames } from './flow/dataNames'
import { alignSavePins } from './flow/outputLinks'
import { enableSizeEditor } from './flow/size'
import type { Capabilities, Place, Snapshot } from './flow/types'

import { api, pinSession, resetSession } from './http'
export { api, ApiError } from './http'
export { notify, toast } from './notifications'

export const snapshot = shallowRef<Snapshot>(offline)
export const specs = computed(() => displaySpecs(snapshot.value.capabilities.nodes))
export const online = ref(false)
export const connecting = ref(false)
export const reason = ref('')
export const roots = shallowRef<Place[]>([])
async function readRoots(read: (path: string) => Promise<{ roots: Place[] }>) {
  return (await read('/resources')).roots
}
export async function updateRoots() {
  roots.value = await readRoots(api)
}
export async function reconnect() {
  if (location.protocol === 'file:') {
    online.value = false
    reason.value = '本机文件模式可离线编辑。训练时请用 LP-Trainer 服务打开画布。'
    return
  }
  if (connecting.value) return
  connecting.value = true
  try {
    resetSession()
    // A service restart during discovery must not mix two engines' metadata.
    const read = await pinSession()
    const cap = await read<Capabilities>('/capabilities')
    if (cap.closing) throw Error(tx('服务正在正常退出'))
    if (cap.api !== 1 || cap.workflow !== 1) throw Error(tx('服务版本不兼容'))
    const [catalogs, places] = await Promise.all([readCatalogs(cap, offline, read), readRoots(read)])
    const live = { capabilities: cap, catalogs }
    alignDataNames(live, offline)
    alignSavePins(cap, offline.capabilities)
    enableSizeEditor(live, offline)
    roots.value = places
    snapshot.value = live
    online.value = true
    reason.value = ''
  } catch (e) {
    online.value = false
    reason.value = e instanceof Error ? e.message : tx('服务不可用')
  } finally {
    connecting.value = false
  }
}
