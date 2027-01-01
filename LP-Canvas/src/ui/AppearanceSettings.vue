<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { Check, Grid2x2, Map, Sun, Moon, Monitor, Type, Languages } from '@lucide/vue'
import { language, setLanguage } from '../i18n/canvas'
import {
  appearance,
  classic,
  design,
  setDesign,
  font,
  grid,
  minimap,
  setFont,
  setGrid,
  setMinimap,
  setTheme,
  temporaryPreferences,
} from '../theme'
import { fonts } from '../fonts'
import PixelGlyph from './PixelGlyph.vue'
import WorkflowGlyph from './WorkflowGlyph.vue'
import ParamSelect from './ParamSelect.vue'

const designs = [
  {
    id: 'classic',
    get name() {
      return tx('经典')
    },
    get detail() {
      return tx('方格画布、直角节点、像素图标')
    },
  },
  {
    id: 'minimal',
    get name() {
      return tx('简约')
    },
    get detail() {
      return tx('点阵画布、圆角节点、线性图标')
    },
  },
] as const
const modes = [
  {
    id: 'light',
    get label() {
      return tx('浅色主题')
    },
    icon: Sun,
    pixel: 'sun',
  },
  {
    id: 'dark',
    get label() {
      return tx('深色主题')
    },
    icon: Moon,
    pixel: 'moon',
  },
  {
    id: 'system',
    get label() {
      return tx('跟随系统')
    },
    icon: Monitor,
    pixel: 'screen',
  },
] as const
</script>
<template>
  <div class="language">
    <h3 id="language-heading">
      <Languages :size="17" aria-hidden="true" />
      <span lang="zh-CN">界面语言</span>
      <span lang="en">Language</span>
    </h3>
    <div class="languages" role="group" aria-labelledby="language-heading">
      <button
        v-for="code in ['zh-CN', 'en'] as const"
        :key="code"
        :lang="code"
        :aria-pressed="language === code"
        @click="setLanguage(code)"
      >
        <Check :size="15" aria-hidden="true" />
        {{ code === 'en' ? 'English' : '简体中文' }}
      </button>
    </div>
  </div>
  <h3>{{ tx('界面风格') }}</h3>
  <div class="designs" role="group" :aria-label="tx('界面风格')">
    <button
      v-for="item in designs"
      :key="item.id"
      :aria-label="item.name"
      :aria-pressed="design === item.id"
      :title="item.detail"
      @click="setDesign(item.id)"
    >
      <span class="scene" :data-preview-design="item.id" aria-hidden="true">
        <WorkflowGlyph :classic="item.id === 'classic'" />
      </span>
      <span class="design-label">
        <strong>{{ item.name }}</strong>
        <Check v-if="design === item.id" :size="16" aria-hidden="true" />
      </span>
      <span class="detail">{{ item.detail }}</span>
    </button>
  </div>
  <h3>{{ tx('明暗模式') }}</h3>
  <div class="themes" role="group" :aria-label="tx('显示主题')">
    <button
      v-for="mode in modes"
      :key="mode.id"
      :aria-pressed="appearance === mode.id"
      @click="setTheme(mode.id)"
    >
      <PixelGlyph v-if="classic" :name="mode.pixel" :size="14" />
      <component v-else :is="mode.icon" :size="16" aria-hidden="true" />
      {{ mode.label }}
      <Check v-if="appearance === mode.id" class="choice" :size="15" aria-hidden="true" />
    </button>
  </div>
  <div class="canvas-options">
    <label class="font-option">
      <Type :size="16" />
      {{ tx('界面字体') }}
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
      {{ tx('显示网格') }}
      <input
        type="checkbox"
        :checked="grid"
        @change="setGrid(($event.target as HTMLInputElement).checked)"
      />
    </label>
    <label>
      <Map :size="16" />
      {{ tx('显示工作流缩略图') }}
      <input
        type="checkbox"
        :checked="minimap"
        @change="setMinimap(($event.target as HTMLInputElement).checked)"
      />
    </label>
  </div>
  <p v-if="temporaryPreferences" role="status">{{ tx('本地存储不可用，偏好仅在当前页面生效。') }}</p>
  <p v-else>{{ tx('偏好自动保存在本机，导出的工作流不包含这些设置。') }}</p>
</template>
<style scoped>
.language,
.language h3,
.languages {
  display: flex;
  align-items: center;
  gap: 8px;
}
.language {
  justify-content: space-between;
  flex-wrap: wrap;
  padding-bottom: 16px;
  margin-bottom: 20px;
  border-bottom: 1px solid var(--line);
}
.language h3 {
  margin: 0;
}
.language h3 svg {
  color: var(--a);
}
.languages {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4px;
}
.languages button {
  min-height: 34px;
  padding-inline: 10px;
  justify-content: center;
  gap: 6px;
  border: 1px solid var(--control-line);
  color: var(--muted);
  font-size: 13px;
}
.languages button[aria-pressed='false'] svg {
  visibility: hidden;
}
.languages button:is(:hover, [aria-pressed='true']) {
  background: var(--tint-bg);
  color: var(--a);
  border-color: var(--a);
}
h3 {
  margin: 0 0 12px;
  font-size: 14px;
  font-weight: 600;
}
.designs,
.themes {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 24px;
}
.themes {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}
.designs button,
.themes button {
  min-width: 0;
  padding: 10px 12px;
  border: 1px solid var(--control-line);
  background: var(--surface);
  color: var(--muted);
  font-size: 13px;
}
.designs button {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 4px;
  border-radius: var(--radius-card);
  text-align: left;
}
:is(.designs, .themes) button:is(:hover, [aria-pressed='true']) {
  border-color: var(--a);
  color: var(--a);
}
:is(.designs, .themes) button[aria-pressed='true'] {
  background: var(--tint-bg);
  box-shadow: var(--focus-ring);
}
.scene {
  display: grid;
  place-items: center;
  overflow: hidden;
  height: clamp(84px, 17vh, 144px);
  background-color: var(--canvas);
  background-image: var(--grid);
  background-size: 16px 16px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  margin-bottom: 4px;
}
.scene svg {
  --line: color-mix(in srgb, var(--a) 38%, var(--surface));
  --border: color-mix(in srgb, var(--muted) 60%, var(--surface));
  height: 100%;
  max-width: 100%;
  width: auto;
  min-height: 0;
}
.design-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 14px;
}
.detail {
  font-size: 12px;
  color: var(--muted);
  white-space: normal;
  text-wrap: balance;
}
.themes button {
  justify-content: flex-start;
}
.themes .choice {
  margin-left: auto;
}
.canvas-options label {
  min-height: 52px;
  display: flex;
  align-items: center;
  padding: 8px 4px;
  border-top: 1px solid var(--line);
  gap: 8px;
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
@container (max-width: 560px) {
  .designs,
  .themes {
    gap: 8px;
    margin-bottom: 16px;
  }
  h3 {
    margin-bottom: 8px;
  }
  .designs button {
    padding: 6px;
  }
  .themes button {
    gap: 4px;
    padding: 8px 2px;
    justify-content: center;
    font-size: 12px;
  }
  .detail {
    font-size: 11px;
  }
  .scene {
    height: 78px;
  }
  .themes button svg:not(.choice) {
    display: none;
  }
  .themes .choice {
    margin-left: 0;
  }
  .canvas-options select {
    max-width: 64%;
  }
}
@container (max-width: 320px) {
  .canvas-options .font-option {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
  }
  .font-option select {
    grid-column: 1 / -1;
    width: 100%;
    max-width: none;
  }
}
</style>
