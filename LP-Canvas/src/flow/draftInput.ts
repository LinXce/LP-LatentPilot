import { shallowRef } from 'vue'

// The workflow is immutable and undo records are per edit, not per keystroke.
// Track only the focused control until its native change/blur handlers run.
export const draftInput = shallowRef<HTMLInputElement | HTMLTextAreaElement>()

export function trackDraftInput(event: Event) {
  const input = event.target
  if (!(input instanceof HTMLInputElement || input instanceof HTMLTextAreaElement)) return
  if (draftInput.value === input) return
  draftInput.value = input
  input.addEventListener('blur', release, { once: true })
}

function release(event: Event) {
  if (event.target === draftInput.value) draftInput.value = undefined
}

export function finishDraftInput() {
  draftInput.value?.blur()
}
