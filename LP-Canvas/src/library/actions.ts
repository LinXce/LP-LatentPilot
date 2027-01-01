import { computed, ref, shallowRef, onScopeDispose, type Ref } from 'vue'
import { api, notify, snapshot, updateRoots } from '../client'
import { doc, draft, edit, download, focus, replace, select, readonly } from '../flow/editor'
import { exchange } from '../flow/documents'
import { readWorkflow, modelKey, id } from '../flow/graph'
import { selectedItem } from './collections'
import { appendSubsets, emptySlot } from './subsets'
import { captureSubsets, capture, applyPreset } from './bindings'
import {
  supportsSets,
  available,
  opened,
  fetchItem,
  visit,
  message,
  type Item,
  type Draft,
  type Kind,
} from './state'
import type { Block, Params } from '../flow/types'
import { directoryId, resolved } from '../flow/resources'
import { display } from '../flow/labels'

export function useActions(kind: Ref<Kind>, host: Ref<Block | undefined>, error: Ref<string>) {
  const form = shallowRef<Draft>(),
    removing = shallowRef<Item>()
  const pending = ref(false)
  let alive = true
  onScopeDispose(() => {
    alive = false
  })
  const engine = () => snapshot.value.capabilities.engine_version
  function snapshotDraft() {
    const w = draft()
    return { ...w, canvas: __CANVAS_VERSION__, engine: w.engine || engine() }
  }
  function create(fromNode = false) {
    try {
      error.value = ''
      if (kind.value === 'workflow') {
        const payload = snapshotDraft()
        form.value = { kind: 'workflow', name: payload.name, payload }
      } else {
        const n = host.value
        if (fromNode && n?.kind === 'dataset' && kind.value === 'dataset') {
          if (!supportsSets.value) throw Error('请先升级本机服务以保存多个数据集')
          const collection = captureSubsets(doc.value, n)
          form.value = {
            kind: 'dataset',
            name: n.label || doc.value.name,
            collection,
            payload: collection.entries[0].params,
          }
          return
        }
        const payload: Params =
          fromNode && n
            ? capture(doc.value, n, kind.value)
            : kind.value === 'model'
              ? { [modelKey]: n?.params[modelKey] ?? 'moss_image_base' }
              : {}
        const path = payload['data.directory'] ?? payload['model.transformer'] ?? payload['model.root']
        const suggestion = path ? resolved(String(path)).split(/[/\\]/).at(-1) : display(payload[modelKey])
        form.value = { kind: kind.value, name: fromNode ? n?.label || suggestion || '' : '', payload }
      }
    } catch (e) {
      error.value = message(e)
    }
  }
  function revise(row: Item, action: 'copy' | 'edit' | 'update' = 'edit', active?: number) {
    const payload = action === 'update' ? snapshotDraft() : row.payload
    form.value =
      action === 'copy'
        ? {
            kind: row.kind,
            collection: row.collection,
            active,
            name: row.name.slice(0, 114) + ' 副本',
            payload: row.kind === 'workflow' ? { ...payload, id: id() } : payload,
          }
        : {
            kind: row.kind,
            collection: row.collection,
            active,
            name: row.name,
            payload,
            id: row.id,
            revision: row.revision,
            updating: action === 'update',
          }
  }
  async function importFile(event: Event) {
    const input = event.target as HTMLInputElement
    const file = input.files?.[0]
    if (!file) return
    pending.value = true
    try {
      if (file.size > 2 ** 21) throw Error('工作流超过 2 MiB')
      const payload = readWorkflow(await file.text())
      form.value = { name: payload.name, kind: 'workflow', payload }
    } catch (e) {
      error.value = message(e)
    } finally {
      pending.value = false
      input.value = ''
    }
  }
  function exported(row: Item) {
    try {
      const w = readWorkflow(JSON.stringify(row.payload))
      download(row.name + '.lpflow.json', JSON.stringify(exchange(w, engine()), null, 2))
    } catch (e) {
      error.value = message(e)
    }
  }
  const workflow = computed(() => kind.value === 'workflow')
  async function apply(row: Item, onlyDirectory: boolean, index = 0, batch = false) {
    if (pending.value || !available.value || readonly.value) return
    pending.value = true
    error.value = ''
    const before = doc.value,
      target =
        batch && host.value?.kind !== 'dataset' && !emptySlot(before, host.value)
          ? ''
          : (host.value?.id ?? '')
    try {
      const [latest] = await Promise.all([
        fetchItem(row.id),
        row.kind === 'workflow' ? undefined : updateRoots(),
      ])
      if (!alive || readonly.value || !available.value) return
      if (row.revision !== latest.revision || latest.kind !== row.kind)
        throw Error('条目或本机路径已更改，请刷新后重新选择')
      const choice = selectedItem(latest, index)
      if (batch ? latest.issues.length : choice.issues.length)
        throw Error('条目或本机路径已更改，请刷新后重新选择')
      if (before !== doc.value) throw Error('当前画布已经更改，请重新选择')
      if (latest.kind === 'workflow') {
        const w = readWorkflow(JSON.stringify(latest.payload))
        replace(w)
      } else {
        if (batch && (latest.kind !== 'dataset' || !latest.collection))
          throw Error('该数据集不支持批量添加')
        const change =
          batch && latest.collection
            ? appendSubsets(before, latest.collection.entries, target, latest.name, directoryId)
            : applyPreset(before, latest.kind, choice.payload as Params, target, onlyDirectory, directoryId)
        if (change.nodes.length > 1000 || change.edges.length > 4000) throw Error('应用后将超出画布容量')
        if (!edit({ nodes: change.nodes, edges: change.edges })) return
        select(change.selected)
        focus.value = { id: change.selected }
      }
      void visit(latest)
      opened.value = undefined
      const detail = batch
        ? ' · ' + latest.collection?.entries.length + ' 个数据集'
        : latest.collection && latest.collection.entries.length > 1
          ? ' · ' + latest.collection.entries[index].name
          : ''
      notify(
        (latest.kind === 'workflow' ? '已打开「' : '已应用「') + row.name + detail + '」，可按 Ctrl Z 撤销',
      )
    } catch (e) {
      error.value = message(e)
    } finally {
      pending.value = false
    }
  }
  async function removeItem() {
    if (!removing.value || pending.value) return false
    const { id, revision } = removing.value
    pending.value = true
    try {
      await api('/library/remove', { id, revision })
      return true
    } catch (e) {
      error.value = message(e)
      return false
    } finally {
      pending.value = false
      removing.value = undefined
    }
  }
  return { form, removing, pending, create, revise, importFile, exported, workflow, apply, removeItem }
}
