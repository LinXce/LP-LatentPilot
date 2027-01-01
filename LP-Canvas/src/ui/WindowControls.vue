<script setup lang="ts">
import { frame, maximized } from '../desktop'
const edges = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw'] as const
function resize(edge: (typeof edges)[number]) {
  frame(`resize-${edge}`)
}
</script>
<template>
  <div class="window-commands" role="group" aria-label="窗口控制">
    <button
      type="button"
      aria-label="最小化到任务栏"
      title="最小化到任务栏，继续后台训练"
      @click="frame('minimize')"
    >
      <svg viewBox="0 0 16 16"><path d="M2 8.5H14" /></svg>
    </button>
    <button
      type="button"
      :aria-label="maximized ? '还原窗口' : '最大化'"
      :title="maximized ? '还原窗口' : '最大化'"
      @click="frame('maximize')"
    >
      <svg viewBox="0 0 16 16">
        <path :d="maximized ? 'M5 5V2.5H13.5V11H11 M2.5 5.5H10.5V13.5H2.5Z' : 'M2.5 2.5H13.5V13.5H2.5Z'" />
      </svg>
    </button>
    <button
      type="button"
      class="window-exit"
      aria-label="关闭窗口"
      title="退出应用并停止本机训练服务"
      @click="frame('window-close')"
    >
      <svg viewBox="0 0 16 16"><path d="M2.5 2.5 13.5 13.5 M2.5 13.5 13.5 2.5" /></svg>
    </button>
  </div>
  <template v-if="!maximized">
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
