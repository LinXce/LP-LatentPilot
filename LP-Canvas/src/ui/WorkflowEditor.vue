<script setup lang="ts">
import { nextTick, ref } from 'vue'
import { PanelLeft, PanelRight } from '@lucide/vue'
import { tx } from '../i18n/core.ts'
import { motion } from '../theme'
import { editorView, parameterMode, library, inspector } from '../flow/editor'
import Canvas from './Canvas.vue'
import Library from './Library.vue'
import Inspector from './Inspector.vue'
import PaneDivider from './PaneDivider.vue'
import SimpleConfig from './SimpleConfig.vue'
import TrainingPanel from './TrainingPanel.vue'

defineProps<{ resume: boolean }>()
defineEmits<{ close: []; parameters: [mode?: 'simple' | 'panel'] }>()
const board = ref<InstanceType<typeof Canvas>>()
const root = ref<HTMLElement>()
type Side = 'library' | 'inspector'
const panels = { library, inspector }

function leaving(element: Element) {
  // The old pane may remain visible briefly, but it must leave tab order now.
  element.setAttribute('inert', '')
}
function place(k: string) {
  board.value?.place(k)
  if (innerWidth < 900) library.value = false
}
function closeSides() {
  library.value = false
  inspector.value = false
}
async function show(side: Side, visible: boolean, e: MouseEvent | KeyboardEvent) {
  if (visible && innerWidth < 900) closeSides()
  panels[side].value = visible
  if (e instanceof MouseEvent && e.detail) return
  await nextTick()
  if (!root.value || panels[side].value !== visible || root.value.closest('[inert]')) return
  const pane = root.value.querySelector<HTMLElement>('.' + side + ':not([inert])')
  const focus = visible
    ? (pane?.querySelector<HTMLInputElement>('.filter input') ??
      pane?.querySelector<HTMLButtonElement>('.pane-title button'))
    : root.value.querySelector<HTMLButtonElement>(side === 'library' ? '.expand-left' : '.expand-right')
  focus?.focus({ preventScroll: true })
}
function closeOverlay(e: KeyboardEvent) {
  if (innerWidth >= 900 || e.defaultPrevented || e.isComposing || parameterMode.value) return
  if (!(e.target instanceof Element) || !e.target.closest('.pane')) return
  if (e.target.matches('input,select,textarea') && !e.target.closest('.filter')) return
  e.preventDefault()
  void show(library.value ? 'library' : 'inspector', false, e)
}

defineExpose({
  fitAll: () => board.value?.fitAll(),
  cancel: () => board.value?.cancel(),
  menu: () => board.value?.menu(),
})
</script>
<template>
  <div
    id="workflow-editor"
    ref="root"
    class="workspace"
    :class="{ 'form-editor': parameterMode }"
    @keydown.esc="closeOverlay"
  >
    <SimpleConfig v-if="editorView === 'simple'" @full="$emit('parameters')" @close="$emit('close')" />
    <TrainingPanel
      v-else-if="parameterMode"
      @simple="$emit('parameters', 'simple')"
      @close="$emit('close')"
    />
    <template v-else>
      <Transition name="dismiss" :css="motion" @before-leave="leaving">
        <Library
          v-if="library"
          :class="{ isolated: board?.interacting }"
          @place="place"
          @collapse="show('library', false, $event)"
        />
      </Transition>
      <PaneDivider v-if="library" pane="library" />
      <div v-if="library || inspector" class="shade" @click="closeSides"></div>
      <main>
        <Canvas ref="board" :resume="resume" />
        <button
          v-if="!library"
          :title="tx('打开节点库')"
          class="hud expand-left"
          :aria-label="tx('打开节点库')"
          @click="show('library', true, $event)"
        >
          <PanelLeft />
        </button>
        <button
          v-if="!inspector"
          :title="tx('打开参数')"
          class="hud expand-right"
          :aria-label="tx('打开参数')"
          @click="show('inspector', true, $event)"
        >
          <PanelRight />
        </button>
      </main>
      <Transition name="dismiss" :css="motion" @before-leave="leaving">
        <Inspector
          v-if="inspector"
          @expand="$emit('parameters')"
          @collapse="show('inspector', false, $event)"
        />
      </Transition>
      <PaneDivider v-if="inspector" pane="inspector" />
    </template>
  </div>
</template>
