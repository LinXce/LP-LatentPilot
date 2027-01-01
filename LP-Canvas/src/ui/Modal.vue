<script setup lang="ts">
import { tx, closeLabel } from '../i18n/core.ts'
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Minus, X } from '@lucide/vue'
import { isDesktop, frame } from '../desktop'
import { lockedDialogs } from '../exitGate'
import WindowControls from './WindowControls.vue'
const props = defineProps<{
  title: string
  inline?: boolean
  hideMinimize?: boolean
  focusClose?: boolean
  closeLocked?: boolean
}>()
const emit = defineEmits<{ close: [] }>()
const layer = ref<HTMLDialogElement>()
// When a drag crosses the dialog edge Chromium sends the click to the
// common ancestor (the dialog). Only a tap wholly on the backdrop dismisses.
let pressed: PointerEvent | undefined
function onBackdrop(event: MouseEvent) {
  const dialog = layer.value
  if (props.inline || props.closeLocked || !dialog || event.target !== dialog) return false
  const box = dialog.getBoundingClientRect()
  return (
    event.clientX < box.left ||
    event.clientX >= box.right ||
    event.clientY < box.top ||
    event.clientY >= box.bottom
  )
}
function startPress(event: PointerEvent) {
  pressed = event.isPrimary && event.button === 0 && onBackdrop(event) ? event : undefined
}
function dismiss(event: MouseEvent) {
  const from = pressed
  pressed = undefined
  if (!from || event.detail !== 1 || !onBackdrop(event)) return
  if (event instanceof PointerEvent && from.pointerId !== event.pointerId) return
  if (Math.hypot(event.clientX - from.clientX, event.clientY - from.clientY) <= 6) emit('close')
}
if (isDesktop)
  watch(
    () => props.closeLocked && !props.inline && !props.hideMinimize,
    (locked, _, cleanup) => {
      if (!locked) return
      lockedDialogs.value++
      cleanup(() => {
        lockedDialogs.value--
      })
    },
    { immediate: true },
  )
onMounted(() => {
  if (!props.inline) layer.value?.showModal()
})
// Close before removing the element so the browser can return focus to its opener.
onBeforeUnmount(() => {
  if (!props.inline) layer.value?.close()
})
</script>
<template>
  <component
    :is="inline ? 'section' : 'dialog'"
    ref="layer"
    :class="{ 'inline-window': inline }"
    class="modal"
    :aria-label="title"
    :aria-busy="closeLocked || undefined"
    @cancel.prevent="!closeLocked && emit('close')"
    @keydown="!inline && $event.stopPropagation()"
    @pointerdown.capture="startPress"
    @pointercancel="pressed = undefined"
    @click.self="dismiss"
  >
    <header v-if="!inline">
      <strong>{{ title }}</strong>
      <slot name="heading" />
      <div class="grow" />
      <button
        v-if="isDesktop && !hideMinimize"
        :aria-label="tx('最小化并保留对话框')"
        :title="tx('最小化到任务栏，保留对话框')"
        @click="frame('minimize')"
      >
        <Minus :size="16" />
      </button>
      <button
        :aria-label="tx('关闭对话框')"
        :autofocus="focusClose"
        :disabled="closeLocked"
        :title="closeLocked ? tx('正在处理，请稍候') : closeLabel()"
        @click="emit('close')"
      >
        <X :size="17" />
      </button>
    </header>
    <div class="modal-content"><slot /></div>
    <footer v-if="$slots.footer"><slot name="footer" /></footer>
    <WindowControls v-if="isDesktop && !inline && !hideMinimize" floating />
  </component>
</template>
