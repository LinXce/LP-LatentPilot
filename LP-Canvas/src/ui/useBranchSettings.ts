import { computed, ref } from 'vue'
import { specs } from '../client'
import { add, doc, readonly } from '../flow/editor'
import { sinks } from '../flow/outputLinks'
import { parameterRows } from '../flow/parameterRows'
import type { Block } from '../flow/types'
import { hasSettings, inputPosition, optionalSettings, parameterSections } from '../flow/parameterSections'
import { review, runTarget } from './setup'

export function visibleSectionIndex(root: HTMLElement, selector: string) {
  if (root.scrollHeight <= root.clientHeight) return 0
  const boxes = root.querySelectorAll<HTMLElement>(selector)
  if (boxes.length < 2) return 0
  if (root.scrollTop + root.clientHeight >= root.scrollHeight - 2) return boxes.length - 1
  const top = root.getBoundingClientRect().top + 30
  // Sections are vertically stacked in both editors. Query the live layout,
  // including resized, wrapped and newly expanded fields, in logarithmic time.
  let first = 0,
    last = boxes.length
  while (first + 1 < last) {
    const mid = (first + last) >>> 1
    if (boxes[mid].getBoundingClientRect().top <= top) first = mid
    else last = mid
  }
  return first
}

// Both editors read the same connected owners and use normal graph edits.
// Only the active view subscribes to branch changes.
export function useBranchSettings(includeNode?: (node: Block) => boolean) {
  const includeOthers = ref(false)
  const target = computed(() => runTarget.value?.id ?? '')
  const available = computed(() =>
    readonly.value ? [] : optionalSettings(doc.value, specs.value, runTarget.value),
  )
  function attachSetting(kind: string) {
    const task = runTarget.value
    if (!task || !available.value.includes(kind)) return
    return add(kind, inputPosition(doc.value, task, kind), {
      node: task.id,
      id: kind,
      side: sinks.includes(kind) ? 'out' : 'in',
    })
  }
  const warnings = computed(() => new Map(review.value.map((item) => [item.node.id, item.issues])))
  const hasOthers = computed(
    () =>
      !!target.value &&
      doc.value.nodes.some((n) => !warnings.value.has(n.id) && hasSettings(n, specs.value)),
  )
  const sections = computed(() =>
    parameterSections(doc.value, specs.value, target.value, includeOthers.value)
      .filter(({ node }) => !includeNode || includeNode(node))
      .map((section) => ({
        ...section,
        rows: parameterRows(section.node),
        warnings: warnings.value.get(section.node.id) ?? [],
      }))
      .filter((section) => section.rows.length),
  )
  return { target, sections, available, includeOthers, hasOthers, attachSetting }
}
