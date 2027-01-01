import { tx } from '../i18n/core.ts'
import { computed, shallowRef, watch } from 'vue'
import { snapshot } from '../client'
import { notify } from '../notifications'
import { activePage, doc, readonly } from '../flow/editor'
import { setField } from '../flow/fields'
import { node } from '../flow/graph'
import { rankBudget, rankKey } from '../flow/rankBudget'
import type { Block } from '../flow/types'

// The card and inspector can both unmount on resize. Keep one draft per
// open dialog, owned by the workspace and scoped to the active page.
const request = shallowRef<{ id: string; disabled: boolean }>()
export const rankEditor = computed(() => {
  const target = request.value
  if (!target) return
  const host = node(doc.value, target.id)
  const plan = host && rankBudget(doc.value, host, snapshot.value)
  if (host && plan) return { host, plan, disabled: target.disabled || readonly.value }
})
export function closeRanks() {
  request.value = undefined
}
watch(() => activePage.value.key, closeRanks, { flush: 'sync' })
export function showRanks(host: Block, disabled: boolean) {
  request.value = { id: host.id, disabled }
  if (!rankEditor.value) {
    closeRanks()
    notify(tx('请先检查训练范围、分组是否冲突及自定义投影。若更换过底模，请核对分层 Rank 的层数。'))
  }
}
export function applyRanks(table: number[]) {
  const edit = rankEditor.value
  closeRanks()
  if (edit && !edit.disabled) setField(edit.host, rankKey, table.length ? table : undefined)
}
