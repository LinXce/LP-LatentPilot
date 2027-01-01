import { computed, ref } from 'vue'
import { snapshot } from '../client'
import { doc, edit, readonly } from '../flow/editor'
import { boundKeys } from '../flow/parameterRows'
import { branchIndex } from '../flow/branches'
import { effective } from '../flow/modules'
import { fieldsFor, setPromptList } from '../flow/fields'
import { promptKey, promptList } from '../flow/promptRows'
import type { Block, Value } from '../flow/types'
import { negativeKey, type ApplyPrompts } from './templates'

export function useNodePrompts(props: { node: Block; value: Value; disabled: boolean }) {
  const structured = computed(() => snapshot.value.capabilities.features.includes('prompt_sizes'))
  const fields = computed(() => fieldsFor(props.node))
  const rows = computed(() => promptList(props.value))
  const upgrade = computed(() => !structured.value && rows.value.some((r) => typeof r !== 'string'))
  const locked = computed(() => props.disabled || upgrade.value)
  const parent = computed(() => {
    const index = branchIndex(doc.value)
    const target = index.outgoing.get(props.node.id)?.find((e) => e.port === 'prompts')?.target
    return (target && index.byId.get(target)) || props.node
  })
  const defaults = computed(() => {
    const config = effective(doc.value, parent.value)
    return {
      width: Number(config['sample.width'] ?? fields.value['sample.width']?.default ?? 1024),
      height: Number(config['sample.height'] ?? fields.value['sample.height']?.default ?? 1024),
    }
  })
  const images = computed(() =>
    (rows.value.length ? rows.value : ['']).map((row) =>
      typeof row === 'string' ? { prompt: row, ...defaults.value } : row,
    ),
  )
  const issue = ref('')
  const negativeLocked = computed(() => boundKeys(props.node).has(negativeKey))
  const negative = computed(() => String(effective(doc.value, props.node)[negativeKey] ?? ''))
  const applyPrompts: ApplyPrompts = (set, append) => {
    const live = branchIndex(doc.value).byId.get(props.node.id)
    if (!live || locked.value || readonly.value || !structured.value || boundKeys(live).has(promptKey))
      return false
    issue.value = ''
    if (append) {
      const kept = rows.value.flatMap((_, i) => (images.value[i].prompt.trim() ? [i] : []))
      const list = [...kept.map((i) => rows.value[i]), ...set.rows]
      setPromptList(live, list, (i) => kept.indexOf(i))
      return branchIndex(doc.value).byId.get(live.id)?.params[promptKey] === list
    }
    const params = { ...live.params }
    if (set.rows.length) params[promptKey] = set.rows
    if (set.negative !== undefined && !negativeLocked.value) params[negativeKey] = set.negative
    // Apply both prompt fields as one undoable edit, without touching sampling or seeds.
    return edit({ nodes: doc.value.nodes.map((n) => (n.id === live.id ? { ...live, params } : n)) })
  }

  return {
    structured,
    fields,
    rows,
    upgrade,
    locked,
    defaults,
    images,
    issue,
    negativeLocked,
    negative,
    applyPrompts,
  }
}
