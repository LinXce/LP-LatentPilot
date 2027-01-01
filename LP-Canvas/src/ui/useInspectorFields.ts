import { computed, nextTick, ref, watch, useTemplateRef } from 'vue'
import { specs } from '../client'
import { folds, rememberDetails } from '../theme'
import { current, doc, focus } from '../flow/editor'
import { fieldsFor } from '../flow/fields'
import { useParameterFind } from './useFindShortcut'
import { captionHint } from '../flow/captions'
import { boundKeys, parameterRows, optionalParameter, changedParameter } from '../flow/parameterRows'
import { matchingRows } from '../flow/parameterSearch'
import { effective } from '../flow/modules'
import { focusParameter } from '../flow/fieldIssues'
import { hints } from '../flow/hints'

export function useInspectorFields() {
  const search = useTemplateRef<HTMLInputElement>('fieldSearch')
  const scroller = useTemplateRef<HTMLElement>('fieldList')
  let savedTop = 0
  const needle = ref('')
  const showFavorites = ref(false)
  const keyForDetails = computed(() => JSON.stringify([doc.value.id, current.value?.id]))
  // Jumping to a field may temporarily reveal it without changing the user's preference.
  const reveal = ref(false)
  const advanced = computed(() => reveal.value || !folds.value.split('\n').includes(keyForDetails.value))
  function toggleDetails() {
    rememberDetails(keyForDetails.value, !advanced.value)
    reveal.value = false
  }
  const fieldHelp = ref('')
  watch(keyForDetails, () => {
    savedTop = 0
    showFavorites.value = false
    needle.value = ''
    reveal.value = false
    fieldHelp.value = ''
  })
  const bound = computed(() => (current.value ? boundKeys(current.value) : new Set<string>()))
  const editable = computed(() => (current.value ? parameterRows(current.value, bound.value) : []))
  const fields = computed(() => matchingRows(editable.value, needle.value))
  const common = computed(() =>
    needle.value.trim() ? fields.value : fields.value.filter((row) => !optionalParameter(row)),
  )
  const extra = computed(() => (needle.value.trim() ? [] : fields.value.filter(optionalParameter)))
  const modifiedCount = computed(() => extra.value.filter(changedParameter).length)
  const captionNote = computed(() => {
    const n = current.value
    if (!n || !['subset', 'caption'].includes(n.kind) || needle.value.trim()) return ''
    const values = effective(doc.value, n, specs.value)
    return captionHint(
      String(values['data.caption_format'] ?? 'text'),
      String(values['data.caption_extension'] ?? '.txt'),
    )
  })
  const warnings = computed(() =>
    current.value
      ? hints(doc.value, current.value, specs.value[current.value.kind], fieldsFor(current.value))
      : [],
  )

  const searching = computed(() => !!needle.value.trim())
  watch(searching, (active) => {
    if (active) savedTop = scroller.value?.scrollTop ?? 0
  })
  watch(
    needle,
    () => {
      if (scroller.value) scroller.value.scrollTop = searching.value ? 0 : savedTop
    },
    { flush: 'post' },
  )
  const { clearSearch, onSearch } = useParameterFind(
    search,
    needle,
    () => {
      const first = fields.value[0]
      if (current.value && first) locate(current.value.id, first.key)
    },
    () => !document.activeElement?.closest('.library'),
  )
  function locate(id: string, key: string) {
    const row = document.getElementById('field-' + key)
    if (!row || !scroller.value?.contains(row)) return
    row.scrollIntoView({ block: 'center', behavior: 'instant' })
    focusParameter(row, id, key)
  }
  watch(
    focus,
    async (request) => {
      const { id, field: key } = request
      if (!id || !key || id !== current.value?.id) return
      showFavorites.value = false
      needle.value = ''
      await nextTick()
      if (request !== focus.value || id !== current.value?.id) return
      if (!advanced.value && extra.value.some((row) => row.key === key)) {
        reveal.value = true
        await nextTick()
      }
      if (request !== focus.value || id !== current.value?.id) return

      locate(id, key)
    },
    { immediate: true },
  )

  return {
    needle,
    searching,
    showFavorites,
    fieldHelp,
    advanced,
    toggleDetails,
    bound,
    editable,
    fields,
    common,
    extra,
    modifiedCount,
    captionNote,
    warnings,
    clearSearch,
    onSearch,
  }
}
