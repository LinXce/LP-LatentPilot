import { computed, ref, shallowRef } from 'vue'
import { offline } from './flow/graph'
import { nodeSearch } from './flow/nodeSearch'
import { alignDataNames } from './flow/dataNames'
import { alignSavePins } from './flow/outputLinks'
import { enableSizeEditor } from './flow/size'
import type { Capabilities, Catalog, Place, Snapshot } from './flow/types'

import { api, resetSession } from './http'
export { api, ApiError } from './http'

export const snapshot = shallowRef<Snapshot>(offline)
export const specs = computed(() => snapshot.value.capabilities.nodes)
export const matchesNode = computed(() => nodeSearch(snapshot.value))
export const online = ref(false)
export const connecting = ref(false)
export const reason = ref('')
export const roots = shallowRef<Place[]>([])
export const toast = ref('')
let toastTime: number
export function notify(message: unknown) {
  window.clearTimeout(toastTime)
  toast.value = message instanceof Error ? message.message : String(message)
  toastTime = window.setTimeout(() => (toast.value = ''), 4700)
}
export async function updateRoots() {
  roots.value = (await api<{ roots: Place[] }>('/resources')).roots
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
    const cap = await api<Capabilities>('/capabilities')
    if (cap.closing) throw Error('服务正在正常退出')
    if (cap.api !== 1 || cap.workflow !== 1) throw Error('服务版本不兼容')
    const catalogs: Record<string, Catalog> = {}
    await Promise.all(
      cap.components.compatibility.map(async (pair) => {
        const got = await api<Catalog>(
          '/catalog?' + new URLSearchParams({ base_model: pair.base_model, adapter: pair.adapter }),
        )
        catalogs[pair.base_model + '/' + pair.adapter] = got
      }),
    )
    await updateRoots()
    const live = { capabilities: cap, catalogs }
    alignDataNames(live, offline)
    alignSavePins(cap, offline.capabilities)
    enableSizeEditor(live, offline)
    snapshot.value = live
    online.value = true
    reason.value = ''
  } catch (e) {
    online.value = false
    reason.value = e instanceof Error ? e.message : '服务不可用'
  } finally {
    connecting.value = false
  }
}
