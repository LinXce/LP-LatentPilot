import { computed, ref, watch } from 'vue'
import { snapshot } from '../client'
import { availableTemplates } from '../flow/templates'
import { filterTemplates, templateHint, templateList, type TemplateChoice } from '../flow/templateSearch'
import type { MossVariant } from '../flow/trainingTemplates'

export function useTemplateFilter(empty?: TemplateChoice) {
  const query = ref('')
  const variant = ref<MossVariant>('Base')
  const expanded = ref(false)
  const choices = computed(() => {
    const { capabilities, catalogs } = snapshot.value
    const list = availableTemplates(capabilities.features, catalogs)
    return empty ? [empty, ...list] : list
  })
  const catalog = computed(() =>
    templateList(filterTemplates(choices.value, query.value), variant.value, expanded.value),
  )
  const filtered = computed(() => catalog.value.items)
  const hint = computed(() => templateHint(choices.value, query.value))
  watch(query, () => {
    expanded.value = false
  })
  function reset() {
    query.value = ''
    expanded.value = false
  }
  return { query, filtered, hint, reset, variant, expanded, catalog }
}
