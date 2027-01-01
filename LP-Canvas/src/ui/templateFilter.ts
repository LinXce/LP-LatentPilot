import { computed, ref } from 'vue'
import { snapshot } from '../client'
import { availableTemplates } from '../flow/templates'
import { filterTemplates, templateHint } from '../flow/templateSearch'
import type { Template } from '../flow/trainingTemplates'

export function useTemplateFilter(empty?: Template & { group: string }) {
  const query = ref('')
  const choices = computed(() => {
    const { capabilities, catalogs } = snapshot.value
    const list = availableTemplates(capabilities.features, catalogs)
    return empty ? [empty, ...list] : list
  })
  const filtered = computed(() => filterTemplates(choices.value, query.value))
  const hint = computed(() => templateHint(choices.value, query.value))
  function reset() {
    query.value = ''
  }
  return { query, filtered, hint, reset }
}
