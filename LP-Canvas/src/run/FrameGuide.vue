<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { Crop, Grid3x3, ArrowLeftRight } from '@lucide/vue'
import type { PromptRow } from '../flow/types'
const props = defineProps<{
  row: PromptRow
  number: number
  multiple: boolean
  review?: boolean
  pending?: boolean
}>()
const grid = ref(false)
const sizes = [
  [1, 1, 1024, 1024],
  [3, 4, 768, 1024],
  [4, 3, 1024, 768],
  [9, 16, 576, 1024],
  [16, 9, 1024, 576],
]
const aspect = computed(() => {
  const { width, height } = props.row
  return width > 0 && height > 0 ? Math.min(32, Math.max(1 / 32, width / height)) : 1
})
function size(width: number, height: number) {
  props.row.width = width
  props.row.height = height
}
</script>
<template>
  <section class="frame-guide" :aria-label="tx('画幅预览')">
    <header>
      <Crop :size="15" />
      <strong>{{ pending ? tx('正在生成 · 画幅预览') : tx('画幅预览') }}</strong>
      <span v-if="multiple">{{ tx('提示词 {0}', number) }}</span>
      <button
        v-if="!pending"
        :aria-pressed="grid"
        :title="tx('切换三分线')"
        :aria-label="tx('切换三分线')"
        @click="grid = !grid"
      >
        <Grid3x3 :size="16" />
      </button>
    </header>
    <div class="guide-canvas">
      <div class="frame" :style="{ '--aspect': aspect }">
        <svg
          viewBox="0 0 256 192"
          preserveAspectRatio="xMidYMid slice"
          shape-rendering="crispEdges"
          aria-hidden="true"
        >
          <defs>
            <path
              id="lp-fir"
              d="M4 0h1v3h1v2h1v2H6v1h1v2h1v2H6v1h2v2h1v2H0v-2h1v-2h2v-1H1v-2h1V8h1V7H2V5h1V3h1z"
            />
            <path id="lp-star" d="M2 0h1v2h2v1H3v2H2V3H0V2h2z" />
            <pattern id="lp-dots" width="4" height="4" patternUnits="userSpaceOnUse">
              <path fill="var(--air)" d="M0 0h1v1H0zm2 2h1v1H2z" />
            </pattern>
          </defs>
          <path fill="var(--sky)" d="M0 0h256v192H0z" />
          <path fill="var(--air)" d="M0 54h256v110H0z" />
          <path fill="var(--dust)" d="M0 81h256v83H0z" />
          <path fill="url(#lp-dots)" d="M0 46h256v8H0zM0 81h256v6H0z" />
          <g fill="var(--light)">
            <use href="#lp-star" x="58" y="45" />
            <use href="#lp-star" x="121" y="19" />
            <use href="#lp-star" x="213" y="29" />
            <path
              d="M30 21h1v1h-1zm125 13h2v2h-2zm-17 10h1v1h-1zM96 31h2v1h-2zm-4 32h1v1h-1zm96-49h1v1h-1zM73 16h2v2h-2z"
            />
          </g>
          <circle cx="177" cy="54" r="19" fill="var(--sun)" />
          <path
            fill="var(--light)"
            d="M0 46h21v-5h11v-3h8v-5h15v4h8v4h6v3h11v3h10v2H0zM119 67h15v-3h9v-4h12v-3h9v4h8v3h17v2h14v2h-84zM197 44h10v-3h9v-6h15v-3h15v5h10v9h-59zM8 69h40v2H8zM62 59h17v2H62zM177 72h32v2h-32z"
          />
          <path
            fill="var(--far)"
            d="M0 90 20 79 33 87 50 77 57 78 82 56 92 66 98 65 126 94 147 81 161 95 184 76 201 86 217 71 256 96v58H0z"
          />
          <path
            fill="var(--light)"
            d="M41 85 50 77 57 78 82 56 92 66 98 65 113 81 97 73 100 80 84 66 79 74 76 71 63 82 67 75 54 84 49 82zM170 88 184 76 201 86 191 83 189 85 184 81 181 85 178 84zM207 80 217 71 236 83 219 78 216 80 216 76z"
          />
          <path
            fill="var(--ridge)"
            d="M0 79 16 67 49 94 74 85 90 102 100 98 135 118 178 95 185 99 202 87 217 96 256 67V157H0z"
          />
          <path
            fill="var(--mist)"
            d="M0 104h29v3h22v3h16v2h22v2h18v3H0zM144 119h22v-4h13v-3h26v-3h25v-2h26v17H144z"
          />
          <path
            fill="var(--pine)"
            d="M0 103 28 115 50 112 94 135 120 138 160 125 181 129 206 118 225 114 256 92v100H0z"
          />
          <path fill="var(--lake)" d="M0 137h256v55H0z" />
          <path
            fill="var(--mist)"
            d="M9 140h58v2H9zm124 6h69v1h-69zm26 6h64v2h-64zM7 157h64v1H7zm118 8h96v2h-96zM23 145h66v1H23z"
          />
          <g fill="var(--ink)">
            <path d="M75 143v-5h9v-8h6v-4h6v-3h12v-5h48v4h4v2h6v8h8v4h7v3h8v4h14v2H69v-2z" />
            <path d="M99 119V98h11V84h2v-6h4v-5h5v-3h7v-2h11v2h6v3h5v5h4v6h2v35z" />
            <path d="M127 73V51h1v22zM120 78l20-26 6 4-17 26z" />
            <path
              fill="var(--light)"
              d="M112 88v-4h2v-5h4v-5h5v-2h6v-2h8v2h-6v4h-5v5h-3v7zm19 0v-4h3v-5h3v-5h3v-2h3v2h5v5h4v5h2v4z"
            />
            <path fill="var(--ridge)" d="M135 88v-3h5v-4h4v-5h4v3h4v5h2v4z" />
            <path fill="var(--light)" d="M113 93h40v23h-40zm-12 7h9v16h-9z" />
            <path fill="var(--far)" d="M139 93h14v23h-14zm-24 17h18v6h-18z" />
            <path d="M108 98h49v3h-49zm11 7h7v11h-7zm19-12h2v23h-2zm-30 20H98v-2h10z" />
            <path
              fill="var(--sun)"
              d="M115 95h5v2h-5zm8 0h5v2h-5zm8 0h5v2h-5zm12 0h4v2h-4zm-22 12h3v4h-3zM139 53l3-4 7 5-3 4z"
            />
            <path fill="#ff955a" d="M128 51h10v3h-10z" />
            <use href="#lp-fir" x="88" y="111" />
            <use href="#lp-fir" x="80" y="121" />
            <use href="#lp-fir" x="157" y="109" />
            <use href="#lp-fir" x="166" y="119" />
          </g>
          <path fill="var(--ridge)" d="M94 127h30v2H94zm14-6h40v2h-40zm30 12h23v2h-23zm-36 5h12v2h-12z" />
          <path
            fill="var(--pine)"
            d="M0 142h17v5h18v6h18v4h13v5h11v4h20v5h11v3h49v-6h12v-4h26v-7h14v-6h24v-8h23v49H0z"
          />
          <g fill="var(--ink)">
            <path d="M0 149h17v7h14v5h19v6h20v6h23v4h10v3h56v-4h15v-3h17v-4h16v-7h23v-8h14v-8h12v46H0z" />
            <use href="#lp-fir" transform="translate(23 111) scale(3)" />
            <use href="#lp-fir" transform="translate(40 134) scale(2)" />
            <use href="#lp-fir" transform="translate(51 118) scale(3)" />
            <use href="#lp-fir" transform="translate(65 140) scale(2)" />
            <use href="#lp-fir" transform="translate(83 143) scale(2)" />
            <use href="#lp-fir" x="97" y="164" />
            <use href="#lp-fir" transform="translate(170 142) scale(2)" />
            <use href="#lp-fir" transform="translate(189 123) scale(3)" />
            <use href="#lp-fir" transform="translate(207 134) scale(2)" />
            <use href="#lp-fir" transform="translate(224 101) scale(4)" />
          </g>
        </svg>
        <div v-if="grid" class="thirds"></div>
        <i v-for="i in 4" :key="i"></i>
      </div>
    </div>
    <div class="dimensions">
      {{ row.width || '—' }} × {{ row.height || '—' }} px
      <span>{{ tx('尺寸示意') }}</span>
    </div>
    <div v-if="!review" class="presets" role="group" :aria-label="tx('常用画幅')">
      <button
        v-for="[a, b, w, h] in sizes"
        :key="a + 'x' + b"
        :title="w + ' × ' + h"
        :aria-pressed="row.width === w && row.height === h"
        @click="size(w, h)"
      >
        <i
          :style="{
            aspectRatio: a + '/' + b,
            width: a >= b ? '17px' : undefined,
            height: a < b ? '17px' : undefined,
          }"
        ></i>
        {{ a }}:{{ b }}
      </button>
      <button @click="size(row.height, row.width)" :aria-label="tx('交换宽高')" :title="tx('交换宽高')">
        <ArrowLeftRight :size="16" />
      </button>
    </div>
  </section>
</template>
<style scoped>
.frame-guide {
  display: flex;
  flex-direction: column;
  min-height: 0;
  min-width: 0;
  isolation: isolate;
  background-color: var(--bg);
  background-image: radial-gradient(circle, var(--grid-line) 0.85px, transparent 1px);
  background-size: 24px 24px;
  --sky: #adc9fc;
  --air: #cadcff;
  --dust: #e1ebff;
  --light: #fff;
  --sun: #ffdc83;
  --far: #9ab6ed;
  --ridge: #7598e5;
  --mist: #b1cafa;
  --pine: #405eb6;
  --ink: #152f79;
  --lake: #91b7f6;
}
:global([data-theme='dark'] .frame-guide) {
  --sky: #172653;
  --air: #294987;
  --dust: #4060a7;
  --light: #d2e3ff;
  --sun: #ffdf98;
  --far: #4867a6;
  --ridge: #305198;
  --mist: #7592d8;
  --pine: #1a3674;
  --ink: #071643;
  --lake: #4770b5;
}
header,
.dimensions,
.presets,
.presets button {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}
header {
  padding: 16px var(--gutter-page);
  color: var(--muted);
}
header button {
  margin-left: auto;
  border: 1px solid var(--line);
  background: var(--surface);
  height: 30px;
  width: 32px;
  color: var(--a);
}
button[aria-pressed='true'] {
  background: var(--active);
  color: var(--a);
  border-color: var(--a);
}
.guide-canvas {
  flex: 1;
  min-height: 0;
  container-type: size;
  display: grid;
  place-items: center;
}
.frame {
  position: relative;
  width: min(84cqw, calc((100cqh - 32px) * var(--aspect)));
  aspect-ratio: var(--aspect);
  box-shadow:
    0 0 0 4px var(--surface),
    0 0 0 5px var(--line),
    var(--shadow-pop);
}
.frame > svg {
  position: absolute;
  inset: 0;
  height: 100%;
  width: 100%;
}
.frame i {
  position: absolute;
  width: 12px;
  height: 12px;
  color: var(--a);
  border-style: solid;
  border-width: 0;
}
.frame i:nth-last-child(4) {
  top: -7px;
  left: -7px;
  border-top-width: 2px;
  border-left-width: 2px;
}
.frame i:nth-last-child(3) {
  top: -7px;
  right: -7px;
  border-top-width: 2px;
  border-right-width: 2px;
}
.frame i:nth-last-child(2) {
  bottom: -7px;
  left: -7px;
  border-bottom-width: 2px;
  border-left-width: 2px;
}
.frame i:last-child {
  bottom: -7px;
  right: -7px;
  border-bottom-width: 2px;
  border-right-width: 2px;
}
.thirds {
  position: absolute;
  inset: 0;
  background:
    linear-gradient(90deg, #fff9 1px, transparent 1px), linear-gradient(#fff9 1px, transparent 1px);
  background-size: calc(100% / 3) calc(100% / 3);
}
.dimensions {
  justify-content: center;
  gap: 12px;
  color: var(--fg);
  font-variant-numeric: tabular-nums;
  margin: 16px 0;
}
.dimensions span {
  color: var(--muted);
  font-size: 12px;
}
.presets {
  justify-content: center;
  gap: 4px;
  padding: 0 16px 24px;
  flex-wrap: wrap;
}
.presets button {
  font-size: 12px;
  gap: 6px;
  padding: 6px 10px;
  background: var(--surface);
  border: 1px solid var(--line);
  min-height: 33px;
}
.presets button:hover,
.presets button[aria-pressed='true'] {
  border-color: var(--a);
  color: var(--a);
  background: var(--active);
}
.presets button i {
  border: 1.5px solid currentColor;
}
@container (max-width:960px) {
  .presets button {
    padding-inline: 7px;
  }
  .presets {
    padding-bottom: 14px;
  }
  .dimensions {
    margin: 10px 0;
  }
  .presets button i {
    display: none;
  }
}
</style>
