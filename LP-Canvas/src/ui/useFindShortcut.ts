import { onMounted, onScopeDispose, type Ref } from 'vue'

// Background editors stay mounted while a tool or a modal is open. Only the
// visible topmost search box may take keyboard focus.
export function useFindShortcut(
  field: Readonly<Ref<HTMLInputElement | null | undefined>>,
  active?: () => boolean,
) {
  function find(event: KeyboardEvent) {
    if (
      event.defaultPrevented ||
      event.isComposing ||
      event.keyCode === 229 ||
      event.shiftKey ||
      event.altKey ||
      !(event.ctrlKey || event.metaKey) ||
      event.key.toLowerCase() !== 'f' ||
      (active && !active())
    )
      return
    const input = field.value
    if (!input || input.disabled || input.closest('[inert]') || !input.getClientRects().length) return
    const scope = document.activeElement?.closest('[data-find-scope]')
    if (scope && !scope.contains(input)) return
    const dialogs = document.querySelectorAll('dialog[open]')
    if (dialogs.length && !dialogs[dialogs.length - 1].contains(input)) return
    event.preventDefault()
    input.focus()
    input.select()
  }
  onMounted(() => window.addEventListener('keydown', find, true))
  onScopeDispose(() => window.removeEventListener('keydown', find, true))
}

export function useParameterFind(
  field: Readonly<Ref<HTMLInputElement | null | undefined>>,
  query: Ref<string>,
  first: () => void,
  active?: () => boolean,
) {
  useFindShortcut(field, active)
  function clearSearch() {
    query.value = ''
    field.value?.focus()
  }
  function onSearch(event: KeyboardEvent) {
    if (
      !query.value ||
      event.defaultPrevented ||
      event.isComposing ||
      event.keyCode === 229 ||
      event.ctrlKey ||
      event.metaKey ||
      event.altKey
    )
      return
    if (event.key === 'Escape') {
      event.preventDefault()
      clearSearch()
    } else if (event.key === 'Enter' && query.value.trim() && !event.repeat) {
      event.preventDefault()
      first()
    }
  }
  return { clearSearch, onSearch }
}
