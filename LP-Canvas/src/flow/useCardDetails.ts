import { computed, ref, shallowRef, watch, type Ref } from 'vue'
import { branchIndex } from './branches'
import { cardSettings } from './cardProperties'
import { detailLayout, type RowPreview } from './detailLayout'
import { cardHeight, cardScale, height, width } from './dimensions'
import { doc, patch, readonly, select, selected, view } from './editor'
import type { Block, View } from './types'

// The graph and its history always contain the original block positions.
// Both painting and hit testing use the same temporary layout.
export function useCardDetails(
  compact: Readonly<Ref<boolean>>,
  size: Readonly<Ref<{ w: number; h: number }>>,
) {
  // A manual height belongs to the workflow. A click on the fold switch
  // temporarily overrides that height without dirtying the saved graph.
  const overrides = ref(new Map<string, { rows: Block['card_rows']; open: boolean }>())
  const preview = shallowRef<RowPreview>()
  // A diagnostic is a temporary view, even inside a folded subworkflow.
  // Never write the reveal (or the space it needs) into the user's graph.
  const target = shallowRef<{ id: string; details: boolean }>()
  function showField(id: string, key: string) {
    const block = branchIndex(doc.value).byId.get(id)
    if (!block) return
    const details = cardSettings(block).extra.some((row) => row.key === key)
    target.value = { id, details }
  }
  watch(selected, (ids) => {
    if (target.value && (ids.length !== 1 || ids[0] !== target.value.id)) target.value = undefined
  })
  const unfolded = computed(() => {
    const block = target.value && branchIndex(doc.value).byId.get(target.value.id)
    return block?.folded ? block.id : undefined
  })
  const nodes = computed(() => {
    const w = doc.value
    const block = target.value && branchIndex(w).byId.get(target.value.id)
    if (!block || (!block.folded && !block.bundle?.compact)) return w.nodes
    // projectBundles shows the group's real members if one member is open.
    return w.nodes.map((n) =>
      n.id === block.id ? { ...n, folded: false, bundle: n.bundle && { ...n.bundle, compact: false } } : n,
    )
  })
  function toggleFold(id: string) {
    const block = branchIndex(doc.value).byId.get(id)
    if (!block || readonly.value) return
    const temporary = unfolded.value === id
    target.value = undefined
    if (!temporary) patch(id, { folded: !block.folded })
  }
  function isOpen(n: Block) {
    if (target.value?.id === n.id && target.value.details) return true
    const override = overrides.value.get(n.id)
    return override && override.rows === n.card_rows ? override.open : !!n.card_rows
  }
  const detailMoves = new Map<string, { before: View; after: View }>()
  watch(
    () => doc.value.id,
    () => {
      overrides.value.clear()
      preview.value = undefined
      target.value = undefined
      detailMoves.clear()
    },
  )
  const counts = computed(() => {
    const visible = new Map<string, number>()
    if (compact.value) return visible
    for (const block of nodes.value) {
      if (!block.folded && isOpen(block)) {
        const count = cardSettings(block).extra.length
        if (count) visible.set(block.id, count)
      }
    }
    return visible
  })
  const displayed = computed(() => {
    const live = preview.value
    const visible = counts.value
    // Dragging the lower edge can open a previously closed list.
    const rows =
      live && !compact.value && !visible.has(live.id) ? new Map(visible).set(live.id, live.rows) : visible
    return detailLayout(nodes.value, rows, live, unfolded.value)
  })
  const byId = computed(() =>
    displayed.value === doc.value.nodes
      ? branchIndex(doc.value).byId
      : new Map(displayed.value.map((n) => [n.id, n])),
  )
  function restoreView(id: string) {
    const move = detailMoves.get(id)
    if (move && move.after === view.value) view.value = move.before
    detailMoves.delete(id)
  }
  function toggleDetails(id: string) {
    const block = branchIndex(doc.value).byId.get(id)
    if (!block) return
    const open = !isOpen(block)
    if (target.value?.id === id) target.value = { id, details: false }
    overrides.value.set(id, { rows: block.card_rows, open })
    if (!open) {
      // Return from an automatic pan only if the user hasn't navigated since.
      restoreView(id)
      return
    }
    reveal(id, block.card_rows === 'all')
  }
  function reveal(id: string, all = false) {
    const n = byId.value.get(id)
    if (!n) return
    const v = view.value
    const { w, h } = size.value
    const top = n.y * v.zoom + v.y
    // An explicit "show all" may need more than a pan. Never zoom through
    // the compact-card threshold, which would hide the requested controls.
    if (all) {
      const zoom = Math.min(v.zoom, Math.max(0.48, Math.min((w - 32) / width(n), (h - 100) / height(n))))
      const left = n.x * v.zoom + v.x
      const x = Math.max(16, Math.min(left, w - width(n) * zoom - 16)) - n.x * zoom
      const y = Math.max(20, Math.min(top, h - height(n) * zoom - 80)) - n.y * zoom
      if (v.zoom !== zoom || Math.abs(x - v.x) > 0.1 || Math.abs(y - v.y) > 0.1) {
        const prior = detailMoves.get(id)
        view.value = { zoom, x, y }
        detailMoves.set(id, { before: prior?.after === v ? prior.before : v, after: view.value })
      }
      return
    }
    // Normal expansion keeps the switch and the first new fields visible without altering zoom.
    const bottom = top + height(n) * v.zoom
    // Prefer the whole node. When highly zoomed in, keep the switch and list together.
    const keep = Math.min(
      (cardHeight(n) - 34) * cardScale(n) * v.zoom,
      Math.max(0, height(n) * v.zoom - (h - 104)),
    )
    const dy = Math.min(top + keep - 24, bottom + 80 - h)
    if (dy > 0) {
      view.value = { ...v, y: v.y - dy }
      detailMoves.set(id, { before: v, after: view.value })
    }
  }

  function previewRows(id: string, rows?: number) {
    preview.value = rows === undefined ? undefined : { id, rows }
  }
  function resizeRows(id: string, rows: number, fit = false) {
    const block = branchIndex(doc.value).byId.get(id)
    if (readonly.value || !block) return
    const count = cardSettings(block).extra.length
    if (!count) return
    if (target.value?.id === id) target.value = { id, details: false }
    const limit = rows === 0 ? undefined : rows >= count ? 'all' : rows
    if (overrides.value.get(id)?.rows === limit) overrides.value.delete(id)
    if (limit !== block.card_rows) {
      select(id)
      patch(id, { card_rows: limit })
    } else overrides.value.set(id, { rows: limit, open: rows > 0 })
    if (!rows || (fit && limit !== 'all')) restoreView(id)
    else if (fit) reveal(id, true)
  }
  return { displayed, byId, showField, toggleFold, toggleDetails, previewRows, resizeRows }
}
