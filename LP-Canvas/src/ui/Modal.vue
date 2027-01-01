<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { X } from '@lucide/vue'
defineProps<{ title: string }>()
const emit = defineEmits<{ close: [] }>()
const layer = ref<HTMLDialogElement>()
onMounted(() => layer.value?.showModal())
</script>
<template>
  <dialog
    ref="layer"
    class="modal"
    :aria-label="title"
    @cancel.prevent="emit('close')"
    @keydown.stop
    @click.self="emit('close')"
  >
    <header>
      <strong>{{ title }}</strong>
      <slot name="heading" />
      <div class="grow" />
      <button title="关闭" @click="emit('close')"><X :size="17" /></button>
    </header>
    <div class="modal-content"><slot /></div>
    <footer v-if="$slots.footer"><slot name="footer" /></footer>
  </dialog>
</template>
