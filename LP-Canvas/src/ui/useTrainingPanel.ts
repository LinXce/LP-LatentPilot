import { tx } from '../i18n/core.ts'
import { computed, nextTick, ref, watch } from 'vue'
import { current, doc, focus } from '../flow/editor'
import { useSectionNavigation } from './useSectionNavigation'
import { modifiedRows, parameterSearch } from '../flow/parameterSearch'
import { optionalParameter, changedParameter } from '../flow/parameterRows'
import { hasSettings } from '../flow/parameterSections'
import { specs } from '../client'
import { useBranchSettings } from './useBranchSettings'

export const modes = [
  {
    id: 'common',
    get name() {
      return tx('常用')
    },
  },
  {
    id: 'all',
    get name() {
      return tx('全部参数')
    },
  },
  {
    id: 'changed',
    get name() {
      return tx('已修改')
    },
  },
] as const
type Mode = (typeof modes)[number]['id']
type Section = ReturnType<typeof useBranchSettings>['sections']['value'][number]
export type PanelSection = Section & {
  visible: Section['rows']
  extra: number
  extraChanged: number
  showAll: boolean
}

function projectSection(section: Section) {
  const extra = section.rows.filter(optionalParameter)
  return {
    ...section,
    common: section.rows.filter((row) => !optionalParameter(row)),
    extra: extra.length,
    extraChanged: extra.filter(changedParameter).length,
  }
}
export function useTrainingPanel() {
  const search = ref(''),
    mode = ref<Mode>('common')
  const expanded = ref(new Set<string>())
  const { target, sections, available, includeOthers, hasOthers, attachSetting } = useBranchSettings()
  async function attach(kind: string) {
    const n = attachSetting(kind)
    if (!n) return
    leaveSearch()
    if (mode.value === 'changed') mode.value = 'common'
    await nextTick()
    await locate(n.id, '', true)
  }

  const groups = computed(() => sections.value.map(projectSection))
  const filtered = computed<PanelSection[]>((previous) => {
    const q = search.value.trim().toLowerCase()
    const match = q ? parameterSearch(q) : undefined
    const result: PanelSection[] = []
    for (const group of groups.value) {
      const { node, rows } = group
      const showAll = expanded.value.has(node.id)
      let visible = rows
      if (match) {
        if (
          !group.name.toLowerCase().includes(q) &&
          !specs.value[node.kind].title.toLowerCase().includes(q)
        )
          visible = match(rows)
      } else if (mode.value === 'changed') visible = modifiedRows(rows)
      else if (mode.value === 'common' && !showAll) visible = group.common
      if (!visible.length && (match || mode.value === 'changed')) continue
      // Typing the next character often leaves every field of a section
      // unchanged. Preserve its identity so inputs and help stay in place.
      const prior = previous?.[result.length]
      if (
        prior &&
        prior.rows === rows &&
        prior.showAll === showAll &&
        prior.visible.length === visible.length &&
        visible.every((row, i) => row === prior.visible[i])
      )
        result.push(prior)
      else result.push({ ...group, visible, showAll })
    }
    return previous?.length === result.length && result.every((row, i) => row === previous[i])
      ? previous
      : result
  })
  const { active, page, pageCount, display, reset, leaveSearch, scroll, resumeTracking, locate } =
    useSectionNavigation(filtered, search, mode, includeOthers)
  const count = computed(() => filtered.value.reduce((total, r) => total + r.visible.length, 0))
  function toggle(id: string) {
    if (expanded.value.has(id)) expanded.value.delete(id)
    else expanded.value.add(id)
  }
  watch(
    () => [doc.value.id, target.value] as const,
    ([id, task], [prior, oldTask]) => {
      if (id === prior && task === oldTask) return
      includeOthers.value = false
      expanded.value.clear()
      reset()
    },
  )
  // Parameter links from preparation, checks or resource insertion must not
  // vanish when there is no mounted graph to handle the focus request.
  watch(focus, async (request) => {
    const { id, field: key, details } = request
    if (!id) return
    leaveSearch()
    if (!sections.value.some((row) => row.node.id === id)) includeOthers.value = true
    if (details) expanded.value.add(id)
    if (key || mode.value === 'changed') mode.value = 'all'
    await nextTick()
    if (request === focus.value) await locate(id, key, true)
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
    leaveSearch,
    display,
    count,
    toggle,
    scroll,
    resumeTracking,
    locate,
    initial,
  }
}
