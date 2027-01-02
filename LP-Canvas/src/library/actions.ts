import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, onScopeDispose, type Ref } from 'vue'
import { api, notify, updateRoots } from '../client'
import {
  activePage,
  doc,
  pageDraft,
  edit,
  saveText,
  focus,
  openPage,
  select,
  readonly,
  markSaved,
  libraryRenamed,
  libraryRemoved,
} from '../flow/editor'
import { workflowForm } from './workflowSave'
import { forExport, importLocal } from '../flow/workflowTransfer'
import { exceedsCapacity } from '../flow/workflowSize'
import { readWorkflow, modelKey, id } from '../flow/graph'
import { selectedItem } from './collections'
import { effective } from '../flow/modules'
import { appendSubsets, datasetResource, emptySlot, newDataset } from './subsets'
import { captureSubsets, capture, applyPreset, pairGroup, applyPair } from './bindings'
import {
  supportsSets,
  available,
  opened,
  fetchItem,
  visit,
  message,
  type Item,
  type Summary,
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
  function create(fromNode = false, pair = false) {
    try {
      error.value = ''
      if (kind.value === 'workflow') {
        form.value = workflowForm(activePage.value, !!activePage.value.binding)
      } else {
        const n = host.value
        if (kind.value === 'dataset' && (pair || (fromNode && n?.kind === 'slider'))) {
          const collection = pairGroup(fromNode && n ? effective(doc.value, n) : undefined)
          form.value = {
            kind: 'dataset',
            name: fromNode ? n?.label || doc.value.name : '',
            payload: collection.entries[0].params,
            collection,
          }
          return
        }
        if (fromNode && n?.kind === 'dataset' && kind.value === 'dataset') {
          if (!supportsSets.value) throw Error(tx('请先升级本机服务以保存多个数据集'))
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
              : newDataset()
        const path = payload['data.directory'] ?? payload['model.transformer'] ?? payload['model.root']
        const suggestion = path ? resolved(String(path)).split(/[/\\]/).at(-1) : display(payload[modelKey])
        form.value = { kind: kind.value, name: fromNode ? n?.label || suggestion || '' : '', payload }
      }
    } catch (e) {
      error.value = message(e)
    }
  }
  function revise(row: Item, action: 'copy' | 'edit' | 'update' = 'edit', active?: number) {
    let { payload, collection } = row
    if (action === 'copy') {
      if (row.kind === 'workflow') payload = { ...payload, id: id() }
      if (row.kind === 'dataset') {
        payload = datasetResource(payload as Params)
        if (collection) {
          const entries = collection.entries.map((e) => ({ ...e, params: datasetResource(e.params) }))
          collection = { ...collection, entries }
        }
      }
      form.value = {
        kind: row.kind,
        name: tx('{0} 副本', row.name.slice(0, 114)),
        payload,
        collection,
        active,
      }
      return
    }
    const page = activePage.value
    const current = action === 'update' ? pageDraft(page) : undefined
    form.value = {
      kind: row.kind,
      collection,
      active,
      name: row.name,
      payload: current ?? payload,
      onStored:
        current && page.binding?.id === row.id
          ? (saved) => markSaved(page, current, saved, { ...current, name: saved.name })
          : row.kind === 'workflow' && action === 'edit'
            ? (saved) => libraryRenamed(row, saved)
            : undefined,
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
      const payload = await importLocal(file)
      form.value = { name: payload.name, kind: 'workflow', payload }
    } catch (e) {
      error.value = message(e)
    } finally {
      pending.value = false
      input.value = ''
    }
  }
  async function exported(row: Item) {
    try {
      const w = readWorkflow(JSON.stringify(row.payload))
      const copy = await forExport(w)
      await saveText(copy.name + '.lpflow.json', copy.text)
    } catch (e) {
      error.value = message(e)
    }
  }
  const workflow = computed(() => kind.value === 'workflow')
  async function apply(row: Summary, onlyDirectory: boolean, index = 0, batch = false) {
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
        throw Error(tx('条目或本机路径已更改，请刷新后重新选择'))
      const choice = selectedItem(latest, index)
      if (batch || latest.collection?.paired ? latest.issues.length : choice.issues.length)
        throw Error(tx('条目或本机路径已更改，请刷新后重新选择'))
      if (before !== doc.value) throw Error(tx('当前画布已经更改，请重新选择'))
      if (latest.kind === 'workflow') {
        const w = readWorkflow(JSON.stringify(latest.payload))
        notify(openPage(w, latest))
      } else {
        if (batch && (latest.kind !== 'dataset' || !latest.collection))
          throw Error(tx('该数据集不支持批量添加'))
        const change = latest.collection?.paired
          ? applyPair(before, latest.collection, target)
          : batch && latest.collection
            ? appendSubsets(before, latest.collection.entries, target, latest.name, directoryId, latest.id)
            : applyPreset(before, latest.kind, choice.payload as Params, target, onlyDirectory, directoryId)
        if (exceedsCapacity(change.nodes.length, change.edges.length))
          throw Error(tx('应用后将超出画布容量'))
        const nodes =
          latest.kind === 'dataset' && !batch && !latest.collection?.paired
            ? change.nodes.map((n) => (n.id === change.selected ? { ...n, dataset_id: latest.id } : n))
            : change.nodes
        if (!edit({ nodes, edges: change.edges })) return
        select(change.selected)
        focus.value = { id: change.selected }
      }
      void visit(latest)
      opened.value = undefined
      const detail = latest.collection?.paired
        ? tx(' · 正负配对')
        : batch
          ? tx(' · {0} 个数据集', latest.collection?.entries.length)
          : latest.collection && latest.collection.entries.length > 1
            ? ' · ' + latest.collection.entries[index].name
            : ''
      if (latest.kind !== 'workflow') notify(tx('已应用「{0}{1}」，可按 Ctrl Z 撤销', row.name, detail))
      return true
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
      if (removing.value?.kind === 'workflow') libraryRemoved(id)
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
