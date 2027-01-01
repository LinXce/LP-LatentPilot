<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { classic } from '../theme'
import WorkflowGlyph from './WorkflowGlyph.vue'
import { startOpen } from './setup'
import { Plus, PanelsTopLeft } from '@lucide/vue'
import { readonly } from '../flow/editor'
defineEmits<{ add: [] }>()
</script>
<template>
  <div class="blank-graph">
    <svg
      v-if="classic"
      viewBox="0 0 96 54"
      width="192"
      height="108"
      shape-rendering="crispEdges"
      aria-hidden="true"
    >
      <path fill="var(--klein)" d="M10 2h76v50H10z" />
      <path fill="#94afff" d="M12 4h4v4h-4zm68 42h4v4h-4zM30 16h36v22H30zM34 38h28v3H34z" />
      <path fill="#e5ebff" d="M33 11h30v2h3v3h2v20h-3v2H31v-2h-3V16h2v-3h3zM43 38h10v4h4v2H39v-2h4z" />
      <path fill="var(--klein)" d="M34 16h23v2h2v13h-2v2H34v-2h-2V18h2zM62 21h3v3h-3zm0 5h3v2h-3z" />
      <path
        fill="#a9c0ff"
        d="M35 20h3v3h3v3h-3v3h-3v-3h3v-3h-3zM43 27h9v2h-9zM73 13h2v8h-2zM70 16h8v2h-8zM19 31h1v5h-1zM17 33h5v1h-5z"
      />
    </svg>
    <WorkflowGlyph v-else width="192" height="106" />
    <button v-if="!readonly" class="primary" @click="startOpen = 'templates'">
      <PanelsTopLeft :size="16" />
      {{ tx('从模板开始') }}
    </button>
    <button v-if="!readonly" class="outline" @click="$emit('add')">
      <Plus :size="16" />
      {{ tx('添加第一个节点') }}
    </button>
  </div>
</template>
<style scoped>
.blank-graph {
  position: absolute;
  left: 50%;
  top: 47%;
  transform: translate(-50%, -50%);
  display: grid;
  justify-items: center;
  gap: 8px;
  pointer-events: none;
}
svg {
  margin-bottom: 8px;
}
button {
  width: 100%;
  pointer-events: auto;
}
@container (max-height: 300px) {
  svg {
    display: none;
  }
}
</style>
