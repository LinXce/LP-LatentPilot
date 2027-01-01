<script setup lang="ts">
import { computed, inject } from 'vue'
import ResizeGrip from './ResizeGrip.vue'
import type { Pane } from './paneLayout'
import { paneSizing } from './usePaneWidths'

const names = { menu: '菜单', library: '节点库', inspector: '节点参数' }
const props = defineProps<{ pane: Pane }>()
const { layout, preview, save } = inject(paneSizing)!
const range = computed(() => layout.value[props.pane])
</script>
<template>
  <ResizeGrip
    :data-pane="pane"
    :side="pane === 'inspector' ? 'left' : 'right'"
    :label="'调整' + names[pane] + '宽度'"
    :min="range.min"
    :max="range.max"
    :value="range.width"
    @preview="preview(pane, $event)"
    @change="save(pane, $event)"
    @reset="save(pane, 0)"
  />
</template>
<style scoped>
.resize-grip[data-pane='menu'] {
  left: calc(var(--rail-wide) - 4px);
}
.resize-grip[data-pane='library'] {
  z-index: 7;
  left: calc(var(--library-width) - 3px);
}
.resize-grip[data-pane='inspector'] {
  z-index: 7;
  right: calc(var(--inspector-width) - 3px);
}
</style>
