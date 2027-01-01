<script setup lang="ts">
// The parent handles input and the surface transform. This SVG only changes
// when an endpoint, the visible edge set or the active path actually changes.
defineProps<{
  wires: { key: string; d: string; stroke: string; target: string }[]
  selected: string
  participants: Set<string>
  hasTarget: boolean
  trace: string
}>()
</script>

<template>
  <svg class="wires" aria-hidden="true">
    <g
      v-for="e in wires"
      :key="e.key"
      v-memo="[e, selected === e.key, hasTarget, participants.has(e.target)]"
      :data-edge="e.key"
      :class="{ picked: selected === e.key }"
    >
      <path :d="e.d" :stroke="e.stroke" :class="{ faint: hasTarget && !participants.has(e.target) }" />
      <path :d="e.d" class="hit" />
    </g>
    <g v-if="trace" class="wire-preview">
      <path class="wire-halo" :d="trace" />
      <path class="wire-trace" :d="trace" />
    </g>
  </svg>
</template>
