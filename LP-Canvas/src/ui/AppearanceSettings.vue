<script setup lang="ts">
import { Check, Grid2x2, Map } from '@lucide/vue'
import { appearance, grid, minimap, setGrid, setMinimap, setTheme, temporaryPreferences } from '../theme'
import PixelGlyph from './PixelGlyph.vue'
import { font, fonts, setFont } from '../theme'
import ParamSelect from './ParamSelect.vue'

const modes = [
  { id: 'light', label: '浅色主题', icon: 'sun', colors: ['light'] },
  { id: 'dark', label: '深色主题', icon: 'moon', colors: ['dark'] },
  { id: 'system', label: '跟随系统', icon: 'screen', colors: ['light', 'dark'] },
] as const
</script>
<template>
  <div class="themes" role="group" aria-label="显示主题">
    <button
      v-for="mode in modes"
      :key="mode.id"
      :aria-pressed="appearance === mode.id"
      @click="setTheme(mode.id)"
    >
      <span class="scene" aria-hidden="true">
        <svg v-for="color in mode.colors" :key="color" :data-preview-theme="color" viewBox="0 0 160 88">
          <path
            d="M60 22C82 22 74 38 96 38M60 66C82 66 74 50 96 50"
            fill="none"
            stroke="var(--a)"
            stroke-width="2"
          />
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
        </svg>
      </span>
      <span class="mode-label">
        <PixelGlyph :name="mode.icon" :size="14" />
        {{ mode.label }}
        <Check v-if="appearance === mode.id" class="choice" :size="15" />
      </span>
    </button>
  </div>
  <div class="canvas-options">
    <label>
      界面字体
      <ParamSelect
        :value="font"
        @change="setFont(fonts[($event.target as HTMLSelectElement).selectedIndex].id)"
      >
        <option
          v-for="face in fonts"
          :key="face.id"
          :value="face.id"
          :style="{ fontFamily: face.family + ', var(--sans)' }"
        >
          {{ face.label }}
        </option>
      </ParamSelect>
    </label>
    <label>
      <Grid2x2 :size="16" />
      显示网格
      <input
        type="checkbox"
        :checked="grid"
        @change="setGrid(($event.target as HTMLInputElement).checked)"
      />
    </label>
    <label>
      <Map :size="16" />
      显示工作流缩略图
      <input
        type="checkbox"
        :checked="minimap"
        @change="setMinimap(($event.target as HTMLInputElement).checked)"
      />
    </label>
  </div>
  <p v-if="temporaryPreferences" role="status">本地存储不可用，偏好仅在当前页面生效。</p>
  <p v-else>偏好自动保存在本机，导出的工作流不包含这些设置。</p>
</template>
<style scoped>
.themes {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin-block: 2px 16px;
}
.themes button {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  padding: 4px;
  gap: 0;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--muted);
}
.themes button:hover,
.themes button[aria-pressed='true'] {
  border-color: var(--a);
  color: var(--a);
}
.themes button[aria-pressed='true'] {
  background: var(--raised);
  box-shadow: 2px 2px var(--offset);
}
.scene {
  position: relative;
  display: block;
  aspect-ratio: 160 / 88;
}
.scene svg {
  position: absolute;
  inset: 0;
  background-color: var(--surface);
  background-size: 8% 14.545%;
  background-image:
    linear-gradient(to right, var(--grid-line) 1px, transparent 1px),
    linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px);
}
.scene svg + svg {
  clip-path: polygon(62% 0, 100% 0, 100% 100%, 38% 100%);
}
.mode-label {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  padding: 10px 8px 6px;
}
.mode-label .choice {
  margin-left: auto;
}
.canvas-options label {
  min-height: 43px;
  display: flex;
  align-items: center;
  padding: 8px 3px;
  border-top: 1px solid var(--line);
  gap: 10px;
  cursor: pointer;
  font-size: 13px;
}
.canvas-options svg {
  color: var(--muted);
}
.canvas-options select {
  margin-left: auto;
  max-width: 72%;
  min-height: 32px;
}
.canvas-options input[type='checkbox'] {
  width: 17px;
  height: 17px;
  padding: 0;
  margin-left: auto;
  cursor: pointer;
  accent-color: var(--a);
}
.canvas-options input:focus-visible {
  outline: 2px solid var(--a);
  outline-offset: 2px;
  box-shadow: none;
}
@media (max-width: 540px) {
  .themes {
    gap: 6px;
  }
  .mode-label {
    padding: 8px 0 5px;
    justify-content: center;
    font-size: 12px;
    gap: 4px;
  }
  .mode-label .pixel {
    display: none;
  }
  .mode-label .choice {
    margin-left: 0;
  }
}
</style>
