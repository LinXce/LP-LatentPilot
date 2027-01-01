<script setup lang="ts">
defineProps<{ classic?: boolean }>()
</script>
<template>
  <svg aria-hidden="true" viewBox="0 0 160 88">
    <path
      d="M60 22C82 22 74 38 96 38M60 66C82 66 74 50 96 50"
      fill="none"
      stroke="var(--a)"
      stroke-width="2"
    />
    <template v-if="classic">
      <g v-for="y in [9, 53]" :key="y" :transform="'translate(14 ' + y + ')'">
        <path d="M0 0h46v26H0z" fill="var(--panel)" stroke="var(--border)" />
        <path d="M1 1h44v7H1z" fill="var(--raised)" />
        <path d="M6 13h30v3H6zm0 6h19v3H6z" fill="var(--line)" />
        <path d="M43 10h6v6h-6z" fill="var(--a)" />
      </g>
      <path d="M96 19h50v50H96z" fill="var(--surface)" stroke="var(--a)" />
      <path d="M96 19h50v10H96z" fill="var(--klein)" />
      <path d="M92 35h7v6h-7zm0 12h7v6h-7z" fill="var(--a)" />
      <path d="M105 37h30v3h-30zm0 12h21v3h-21zm0 10h31v4h-31z" fill="var(--line)" />
    </template>
    <template v-else>
      <g v-for="y in [9, 53]" :key="y" :transform="'translate(14 ' + y + ')'">
        <rect width="46" height="26" rx="5" fill="var(--surface)" stroke="var(--border)" />
        <path d="M6 6h23v3H6zm0 7h34v3H6zm0 6h19v3H6z" fill="var(--border)" />
        <circle cx="46" cy="13" r="3" fill="var(--a)" />
      </g>
      <rect x="96" y="19" width="50" height="50" rx="6" fill="var(--surface)" stroke="var(--a)" />
      <rect x="98" y="21" width="46" height="12" rx="4" fill="var(--active)" />
      <path d="M104 25h23v4h-23z" fill="var(--a)" />
      <circle v-for="y in [38, 50]" :key="y" cx="96" :cy="y" r="3" fill="var(--a)" />
      <path d="M105 38h30v3h-30zm0 10h21v3h-21zm0 10h31v4h-31z" fill="var(--border)" />
    </template>
  </svg>
</template>
