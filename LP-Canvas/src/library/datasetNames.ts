import { computed, ref, shallowRef, watch, type Ref } from 'vue'
import { api, online, snapshot } from '../client'
import { directoryId } from '../flow/resources'
import { errorMessage } from '../format'

export type DatasetChoice = {
  id: string
  revision: number
  name: string
  entry: string
  ref: string
  index: number
}

export const hasDatasetChoices = computed(
  () => online.value && snapshot.value.capabilities.features.includes('dataset_choices'),
)
export const datasetChoices = shallowRef<DatasetChoice[]>([])
export const loadingChoices = ref(false)
export const choicesError = ref('')
let generation = 0

// One shared directory index for all workflow tabs. No per-node file scans.
const byDirectory = computed(() => {
  const entries = new Map<string, DatasetChoice[]>()
  for (const row of datasetChoices.value) {
    const path = directoryId(row.ref)
    const matches = entries.get(path)
    if (matches) matches.push(row)
    else entries.set(path, [row])
  }
  return entries
})

export const choiceTitle = (row: DatasetChoice) => (row.entry ? row.name + ' · ' + row.entry : row.name)

export function selectedDataset(ref: string, selected?: string) {
  const rows = byDirectory.value.get(directoryId(ref))
  if (!rows) return
  if (selected) return rows.find((row) => row.id === selected)
  if (rows.length === 1) return rows[0]
  // Multiple library entries may share files but use different captions.
  // Recent access order must never relabel a saved workflow.
  const exact = rows.filter((row) => row.ref === ref)
  if (exact.length === 1) return exact[0]
}

export function datasetName(ref: string, selected?: string) {
  const match = selectedDataset(ref, selected)
  return match ? choiceTitle(match) : ''
}

export async function refreshChoices() {
  const request = ++generation
  choicesError.value = ''
  if (!hasDatasetChoices.value) {
    loadingChoices.value = false
    datasetChoices.value = []
    return
  }
  loadingChoices.value = true
  try {
    const { items } = await api<{ items: DatasetChoice[] }>('/library/dataset-choices')
    if (request === generation) datasetChoices.value = items
  } catch (error) {
    if (request === generation) choicesError.value = errorMessage(error)
  } finally {
    if (request === generation) loadingChoices.value = false
  }
}

export function useDatasetNames(library: Ref<{ kind: string } | undefined>) {
  watch([hasDatasetChoices, snapshot], () => void refreshChoices(), { immediate: true })
  watch(
    () => library.value?.kind,
    (kind, old) => {
      if (old === 'dataset' && kind !== old) void refreshChoices()
    },
  )
}
