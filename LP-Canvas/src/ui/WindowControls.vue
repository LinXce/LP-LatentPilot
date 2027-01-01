<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { nextTick, onMounted, onBeforeUnmount, ref } from 'vue'
import { LoaderCircle } from '@lucide/vue'
import { frame, maximized } from '../desktop'
import { exitStage } from '../exitGate'
const props = defineProps<{ floating?: boolean }>()
const group = ref<HTMLElement>()
// showModal makes the original title bar inert. Keep real, keyboard-accessible
// frame controls inside the top dialog, without forwarding backdrop clicks.
let observer: ResizeObserver | undefined
onMounted(async () => {
  if (!props.floating) return
  await nextTick()
  const node = group.value
  const source = document.querySelector<HTMLElement>('.topbar .window-commands')
  const dialog = node?.closest('dialog')
  if (!node || !source || !dialog?.open) return
  function layout() {
    if (!node || !source || !dialog?.open) return
    const { width, height } = source.getBoundingClientRect()
    node.style.width = width + 'px'
    node.style.height = height + 'px'
    dialog.style.setProperty('--frame-space', height + 4 + 'px')
  }
  layout()
  observer = new ResizeObserver(layout)
  observer.observe(source)
  node.showPopover?.()
})
onBeforeUnmount(() => observer?.disconnect())
const edges = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw'] as const
function resize(edge: (typeof edges)[number]) {
  frame(`resize-${edge}`)
}
</script>
<template>
  <div
    ref="group"
    class="window-commands"
    :class="{ 'dialog-frame': floating }"
    :popover="floating ? 'manual' : undefined"
    role="group"
    :aria-label="tx('窗口控制')"
  >
    <button
      type="button"
      :aria-label="tx('最小化到任务栏')"
      :title="tx('最小化到任务栏，继续后台训练')"
      @click="frame('minimize')"
    >
      <svg viewBox="0 0 16 16"><path d="M2 8.5H14" /></svg>
    </button>
    <button
      type="button"
      :aria-label="maximized ? tx('还原窗口') : tx('最大化')"
      :title="maximized ? tx('还原窗口') : tx('最大化')"
      @click="frame('maximize')"
    >
      <svg viewBox="0 0 16 16">
        <path :d="maximized ? 'M5 5V2.5H13.5V11H11 M2.5 5.5H10.5V13.5H2.5Z' : 'M2.5 2.5H13.5V13.5H2.5Z'" />
      </svg>
    </button>
    <button
      type="button"
      class="window-exit"
      :aria-label="tx('关闭窗口')"
      :title="exitStage ? tx('正在核对任务…') : tx('退出应用并停止本机训练服务')"
      :aria-busy="!!exitStage"
      @click="!exitStage && frame('window-close')"
    >
      <LoaderCircle v-if="exitStage" class="spin" :size="15" />
      <svg v-else viewBox="0 0 16 16"><path d="M2.5 2.5 13.5 13.5 M2.5 13.5 13.5 2.5" /></svg>
    </button>
  </div>
  <template v-if="!maximized && !floating">
    <i
      v-for="edge in edges"
      :key="edge"
      aria-hidden="true"
      class="window-edge"
      :data-edge="edge"
      :style="{ cursor: edge + '-resize' }"
      @mousedown.left.stop.prevent="resize(edge)"
    />
  </template>
</template>
<style scoped>
.window-commands.dialog-frame {
  position: fixed;
  inset: 0 0 auto auto;
  margin: 0;
  border: 0;
  padding: 0;
  background: color-mix(in srgb, var(--panel), #000 17%);
  color: var(--fg);
  app-region: no-drag;
  -webkit-app-region: no-drag;
}
.dialog-frame button {
  width: 0;
  flex: 1;
  min-width: 0;
  padding: 0;
}
.dialog-frame button:not(.window-exit):hover {
  background: var(--active);
}
@media (prefers-reduced-motion: no-preference) {
  .window-exit .spin {
    animation: checking-exit 0.88s linear infinite;
  }
  @keyframes checking-exit {
    to {
      transform: rotate(360deg);
    }
  }
}
</style>
