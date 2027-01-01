import { computed, onScopeDispose, shallowRef, watch } from 'vue'
import { api, roots, snapshot, specs } from '../client'
import { branchIndex } from '../flow/branches'
import { doc, view } from '../flow/editor'
import { effective } from '../flow/modules'
import { canPreviewDataset } from './state'
import type { Thumb } from './gallery'

type Cover = Extract<Thumb, { url: string }> & { name: string }
export type DatasetPreview = { image: Cover; node: DOMRect; stage: DOMRect }

// One pending hover for the entire graph, including the dense overview.
// Never open a full gallery or keep a bitmap mounted for each dataset.
export function useDatasetHover(blocked: () => boolean) {
  const preview = shallowRef<DatasetPreview>()
  const enabled = computed(
    () => canPreviewDataset.value && snapshot.value.capabilities.features.includes('dataset_cover'),
  )
  const cache = new Map<string, { image: Cover; expires: number }>()
  let anchor: HTMLElement | undefined
  let controller: AbortController | undefined
  let timer = 0

  function hide() {
    if (!anchor) return
    window.clearTimeout(timer)
    controller?.abort()
    controller = undefined
    anchor = undefined
    preview.value = undefined
  }
  function leave(e: PointerEvent) {
    if (anchor && (!(e.relatedTarget instanceof Node) || !anchor.contains(e.relatedTarget))) hide()
  }
  function enter(e: PointerEvent) {
    if (e.pointerType !== 'mouse' || e.buttons || !enabled.value || !(e.target instanceof Element)) return
    const card = e.target.closest<HTMLElement>('.block.subset, .tiny-hit[data-node]')
    const id = card?.dataset.node
    if (!card || !id || card === anchor || blocked()) return
    const node = branchIndex(doc.value).byId.get(id)
    if (node?.kind !== 'subset') return
    const params = effective(doc.value, node, specs.value)
    const ref = params['data.directory']
    if (typeof ref !== 'string' || !ref.trim()) return
    hide()
    anchor = card
    const stage = e.currentTarget as HTMLElement
    const recursive = params['data.recursive'] === true
    const key = JSON.stringify([ref, recursive])
    const valid = () =>
      card === anchor &&
      card.isConnected &&
      card.matches(':hover') &&
      !blocked() &&
      !document.hidden &&
      !stage.closest('[inert]') &&
      !document.querySelector('dialog[open]')
    timer = window.setTimeout(async () => {
      if (!valid()) return hide()
      controller = new AbortController()
      const { signal } = controller
      window.addEventListener('blur', hide, { signal })
      window.addEventListener('keydown', hide, { signal, capture: true })
      document.addEventListener('visibilitychange', hide, { signal })
      try {
        const saved = cache.get(key)
        let image: Cover | null
        if (saved && saved.expires > Date.now()) {
          image = saved.image
        } else {
          image = await api<Cover | null>(
            '/library/gallery/cover',
            { payload: { 'data.directory': ref, 'data.recursive': recursive } },
            true,
            AbortSignal.any([signal, AbortSignal.timeout(5000)]),
          )
          if (signal.aborted) return
          if (!image || !valid()) return hide()
          if (cache.size >= 6) cache.delete(cache.keys().next().value!)
          cache.set(key, { image, expires: Date.now() + 15000 })
        }
        preview.value = { image, node: card.getBoundingClientRect(), stage: stage.getBoundingClientRect() }
      } catch {
        // Missing folders, unreadable images and canceled requests stay silent.
        if (!signal.aborted) hide()
      }
    }, 350)
  }
  watch([view, doc, blocked], hide)
  watch([enabled, roots, snapshot, () => doc.value.id], () => {
    hide()
    cache.clear()
  })
  onScopeDispose(hide)
  return { preview, enter, leave, hide }
}
