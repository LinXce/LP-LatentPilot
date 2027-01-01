import { ref } from 'vue'
import { errorMessage } from './format'

export const toast = ref('')
let toastTime: number
export function notify(message: unknown) {
  window.clearTimeout(toastTime)
  toast.value = errorMessage(message)
  toastTime = window.setTimeout(() => (toast.value = ''), 4700)
}
