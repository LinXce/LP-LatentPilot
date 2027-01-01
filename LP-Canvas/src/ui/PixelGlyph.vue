<script lang="ts">
const glyphs: Record<string, string> = {
  sun: 'M7 0h2v3H7zM7 13h2v3H7zM0 7h3v2H0zM13 7h3v2h-3zM2 2h2v2H2zM12 2h2v2h-2zM2 12h2v2H2zM12 12h2v2h-2zM6 4h4v1h1v1h1v4h-1v1h-1v1H6v-1H5v-1H4V6h1V5h1zM6 6v4h4V6z',
  moon: 'M6 1h4v1H8v2H7v4h1v2h2v1h4v-1h1v2h-2v2h-3v1H6v-1H4v-1H3v-2H2V5h1V3h2V2h1z',
  grid: 'M1 1h6v6H1zM9 1h6v6H9zM1 9h6v6H1zM9 9h6v6H9z',
  sliders: 'M1 3h3V1h2v6H4V5H1zM8 3h7v2H8zM1 11h7v2H1zM10 9h2v2h3v2h-3v2h-2z',
  trace: 'M1 3h5v5H1zM10 9h5v5h-5zM7 5h5v3h-2V7H7zM4 9h2v1h3v2H4z',
  screen: 'M1 2h14v10H9v1h3v2H4v-2h3v-1H1zM3 4v6h10V4zM5 6h2v2H5zM8 8h3v1H8z',
  layers: 'M2 1h13v10h-3v2H9v2H0V6h2zM4 3v6h9V3zM2 8v5h5v-2H2z',
}
</script>
<script setup lang="ts">
defineProps<{ name: string; size?: number }>()
</script>
<template>
  <svg class="pixel" viewBox="0 0 16 16" :width="size ?? 16" :height="size ?? 16" aria-hidden="true">
    <path :d="glyphs[name]" fill-rule="evenodd" />
  </svg>
</template>
