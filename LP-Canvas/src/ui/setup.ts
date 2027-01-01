import { computed, ref } from 'vue'
import { specs } from '../client'
import { doc, selected, edit, jump } from '../flow/editor'
import { finishDraftInput } from '../flow/draftInput'
import { fieldsFor } from '../flow/fields'
import { reviewBranch, fieldOwner } from '../flow/preparation'
import { visibleParameter } from '../flow/parameterRows'
import { branchIndex } from '../flow/branches'
import { preflight } from '../flow/preflight'

export type WorkflowSource = 'templates' | 'local' | 'import'
export const startOpen = ref<WorkflowSource>()
export const prepareOpen = ref(false)
export const targets = computed(() => doc.value.nodes.filter((n) => n.kind === 'train'))
export const chosen = computed(() => targets.value.find((n) => n.id === doc.value.target))
export const previews = computed(() =>
  targets.value.length ? [] : doc.value.nodes.filter((n) => n.kind === 'preview'),
)
export const previewTarget = computed(
  () =>
    previews.value.find((n) => selected.value.includes(n.id)) ??
    (previews.value.length === 1 ? previews.value[0] : undefined),
)
export const runTarget = computed(() => chosen.value || previewTarget.value)
export const review = computed(() =>
  reviewBranch(doc.value, runTarget.value?.id ?? '', specs.value, fieldsFor),
)
export const attention = computed(() =>
  review.value.flatMap((row) => row.issues.map((issue) => ({ row, issue }))),
)
export function selectTarget(id: string) {
  // A selection change can arrive before the active editor's native blur.
  finishDraftInput()
  if (targets.value.some((t) => t.id === id)) edit({ target: id })
  else if (previews.value.some((t) => t.id === id)) selected.value = [id]
}
export function focusSetting(node: string, field = '') {
  const w = doc.value,
    n = branchIndex(w).byId.get(node)
  if (!n) return
  prepareOpen.value = false
  if (!field) return jump(node)
  const owner = fieldOwner(w, n, field, specs.value)
  jump(owner.id, visibleParameter(owner, field))
}
export function reviewOrCheck() {
  const active = runTarget.value
  if (!active) {
    prepareOpen.value = true
    return
  }
  prepareOpen.value = false
  void preflight(active.kind === 'preview' ? 'preview' : 'train', active.id)
}
