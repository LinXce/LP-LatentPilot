import { computed, nextTick, ref, watch, useTemplateRef } from 'vue'
import { add, current, doc, focus, readonly } from '../flow/editor'
import { focusField } from '../flow/fields'
import {
  parameterRows,
  matchingRows,
  modifiedRows,
  optionalParameter,
  changedParameter,
} from '../flow/parameterRows'
import { hasSettings, inputPosition, optionalSettings, parameterSections } from '../flow/parameterSections'
import { specs } from '../client'
import { runTarget, review } from './setup'
import { motion } from '../theme'
import { sinks } from '../flow/outputLinks'

export const modes = [
  { id: 'common', name: '常用' },
  { id: 'all', name: '全部参数' },
  { id: 'changed', name: '已修改' },
] as const
type Mode = (typeof modes)[number]['id']
const pageSize = 18
export function useTrainingPanel() {
  const search = ref(''),
    mode = ref<Mode>('common'),
    includeOthers = ref(false)
  const panel = useTemplateRef<HTMLElement>('panel'),
    directory = useTemplateRef<HTMLElement>('directory'),
    active = ref(''),
    page = ref(0)
  const expanded = ref(new Set<string>())
  const target = computed(() => runTarget.value?.id ?? '')
  const available = computed(() =>
    readonly.value ? [] : optionalSettings(doc.value, specs.value, runTarget.value),
  )
  async function attach(kind: string) {
    const task = runTarget.value
    if (!task || !available.value.includes(kind)) return
    const n = add(kind, inputPosition(doc.value, task, kind), {
      node: task.id,
      id: kind,
      side: sinks.includes(kind) ? 'out' : 'in',
    })
    if (!n) return
    search.value = ''
    if (mode.value === 'changed') mode.value = 'common'
    await nextTick()
    await locate(n.id, '', true)
  }
  const warnings = computed(() => new Map(review.value.map((item) => [item.node.id, item.issues])))
  const hasOthers = computed(
    () =>
      !!target.value &&
      doc.value.nodes.some((n) => !warnings.value.has(n.id) && hasSettings(n, specs.value)),
  )
  const sections = computed(() =>
    parameterSections(doc.value, specs.value, target.value, includeOthers.value)
      .map((section) => ({
        ...section,
        rows: parameterRows(section.node),
        warnings: warnings.value.get(section.node.id) ?? [],
      }))
      .filter((section) => section.rows.length),
  )
  const filtered = computed(() => {
    const q = search.value.trim().toLowerCase()
    return sections.value.flatMap((section) => {
      const { node, rows } = section
      const showAll = expanded.value.has(node.id)
      const found = q
        ? section.name.toLowerCase().includes(q) || specs.value[node.kind].title.toLowerCase().includes(q)
          ? rows
          : matchingRows(rows, q)
        : mode.value === 'changed'
          ? modifiedRows(rows)
          : mode.value === 'all' || showAll
            ? rows
            : rows.filter((r) => !optionalParameter(r))
      if (!found.length && (q || mode.value === 'changed')) return []
      return [
        {
          ...section,
          visible: found,
          extra: rows.filter(optionalParameter).length,
          extraChanged: rows.filter((r) => optionalParameter(r) && changedParameter(r)).length,
          showAll,
        },
      ]
    })
  })
  const pageCount = computed(() => Math.max(1, Math.ceil(filtered.value.length / pageSize)))
  const display = computed(() => filtered.value.slice(page.value * pageSize, (page.value + 1) * pageSize))
  const count = computed(() => filtered.value.reduce((total, r) => total + r.visible.length, 0))
  // Several short sections may share the same scroll limit. Keep the link
  // the user picked highlighted until they start scrolling themselves.
  let directed = false
  function resumeTracking() {
    directed = false
  }
  function resetPosition() {
    resumeTracking()
    active.value = display.value[0]?.node.id ?? ''
    if (panel.value) panel.value.scrollTop = 0
  }
  function reset() {
    page.value = 0
    resetPosition()
    if (directory.value) directory.value.scrollTop = 0
  }
  function toggle(id: string) {
    if (expanded.value.has(id)) expanded.value.delete(id)
    else expanded.value.add(id)
  }
  async function locate(id: string, key = '', instant = false) {
    const index = filtered.value.findIndex((row) => row.node.id === id)
    if (index < 0) return
    const to = Math.floor(index / pageSize)
    const switching = page.value !== to
    page.value = to
    await nextTick()
    const root = panel.value,
      card = root?.querySelectorAll<HTMLElement>('.training-section')[index % pageSize]
    if (!root || !card) return
    const control = key
      ? [...card.querySelectorAll<HTMLElement>('[data-parameter]')].find(
          (item) => item.dataset.parameter === key,
        )
      : undefined
    const item = control ?? card
    const top = root.scrollTop + item.getBoundingClientRect().top - root.getBoundingClientRect().top - 13
    directed = true
    root.scrollTo({ top, behavior: motion.value && !switching && !instant ? 'smooth' : 'instant' })
    active.value = id
    if (control) {
      const field = control.querySelector<HTMLElement>(
        '.control :is(input,textarea,select,button):not(:disabled)',
      )
      focusField(field, id, key)
    }
  }
  function scroll() {
    if (directed) return
    const root = panel.value
    if (!root || root.scrollHeight <= root.clientHeight) return
    const boxes = root.querySelectorAll<HTMLElement>('.training-section')
    let index = 0
    const top = root.getBoundingClientRect().top + 30
    if (root.scrollTop + root.clientHeight >= root.scrollHeight - 2) index = boxes.length - 1
    else
      for (let i = 1; i < boxes.length; i++) {
        if (boxes[i].getBoundingClientRect().top > top) break
        index = i
      }
    const id = display.value[index]?.node.id
    if (id) active.value = id
  }
  watch(pageCount, (pages) => {
    if (page.value >= pages) page.value = pages - 1
  })
  watch([mode, search, includeOthers], reset, { flush: 'post' })
  watch(page, resetPosition, { flush: 'post' })
  watch(
    () => [doc.value.id, target.value] as const,
    ([id, task], [prior, oldTask]) => {
      if (id === prior && task === oldTask) return
      includeOthers.value = false
      search.value = ''
      expanded.value.clear()
      reset()
    },
  )
  watch(
    display,
    () => {
      if (!display.value.some((e) => e.node.id === active.value))
        active.value = display.value[0]?.node.id ?? ''
    },
    { immediate: true },
  )
  watch(
    active,
    () => directory.value?.querySelector('[aria-current="true"]')?.scrollIntoView({ block: 'nearest' }),
    { flush: 'post' },
  )
  // Parameter links from preparation, checks or resource insertion must not
  // vanish when there is no mounted graph to handle the focus request.
  watch(focus, async ({ id, field: key }) => {
    if (!id) return
    search.value = ''
    if (!sections.value.some((row) => row.node.id === id)) includeOthers.value = true
    if (key || mode.value === 'changed') mode.value = 'all'
    await nextTick()
    await locate(id, key, true)
  })
  async function initial() {
    const n = current.value
    if (!n || n.kind === 'train' || !hasSettings(n, specs.value)) return
    if (!sections.value.some((row) => row.node.id === n.id)) includeOthers.value = true
    await locate(n.id, '', true)
  }
  return {
    search,
    mode,
    includeOthers,
    hasOthers,
    available,
    attach,
    active,
    page,
    filtered,
    pageCount,
    display,
    count,
    toggle,
    scroll,
    resumeTracking,
    locate,
    initial,
  }
}
