<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { methodNames } from '../flow/methods.ts'
import { computed } from 'vue'
import { FolderOutput } from '@lucide/vue'
import type { Artifact } from './protocol'
import type { SampleForm, LocalSource } from './trialPlan'
import type { TrialMatrix } from './trialMatrix'

const props = defineProps<{
  matrix: TrialMatrix
  source?: LocalSource
  missing?: Artifact[]
  sample: SampleForm
  canCopy: boolean
  starred: boolean
}>()
defineEmits<{ transfer: [file: Artifact] }>()
defineSlots<{ cell(props: { index: number | undefined }): unknown }>()
const text = computed(() => props.sample.prompts[props.matrix.prompt])
const facts = computed(() => [
  [tx('种子'), props.sample.seed + props.matrix.prompt],
  [tx('尺寸'), text.value.width + ' × ' + text.value.height],
  [tx('采样步数'), props.sample.steps],
  [tx('引导系数'), props.sample.guidance],
])
</script>
<template>
  <section
    class="matrix-body"
    :class="{
      'has-base': matrix.baseline,
      'one-row': matrix.rows.length === 1,
      'base-only': !matrix.rows.length,
    }"
    :style="{ '--cols': matrix.strengths.length, '--ratio': text.width + ' / ' + text.height }"
  >
    <aside>
      <div v-if="matrix.baseline" class="reference">
        <div class="ref-heading">
          <strong>{{ tx('底模对照') }}</strong>
          <span>× 0</span>
        </div>
        <div class="ref-image"><slot name="cell" :index="matrix.reference" /></div>
      </div>
      <div class="conditions">
        <div class="prompt-line">
          <strong>{{ tx('提示词 {0}', matrix.prompt + 1) }}</strong>
          <span class="prompt-text" :title="text.prompt">{{ text.prompt }}</span>
        </div>
        <dl>
          <div v-for="[name, value] in facts" :key="name">
            <dt>{{ name }}</dt>
            <dd>{{ value }}</dd>
          </div>
        </dl>
      </div>
    </aside>
    <div
      v-if="matrix.rows.length"
      class="matrix-scroll"
      tabindex="0"
      role="region"
      :aria-label="tx('提示词 {0} 的权重对比', matrix.prompt + 1)"
    >
      <table class="trial-matrix" :aria-label="tx('权重与强度矩阵')">
        <thead>
          <tr>
            <th scope="col">{{ source ? tx('本地权重') : tx('训练权重') }}</th>
            <th v-for="strength in matrix.strengths" :key="strength" scope="col" :data-strength="strength">
              {{ strength === 0 ? tx('底模对照') : tx('强度') }}
              <b>× {{ strength }}</b>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in matrix.rows" :key="row.asset" :data-asset="row.asset">
            <th scope="row">
              <span
                class="weight-label"
                v-if="source?.weights[row.asset]"
                :title="source.weights[row.asset].name"
              >
                <strong class="local-name">
                  {{ source.weights[row.asset].name.replace(/\.safetensors$/i, '') }}
                </strong>
                <span class="method">
                  {{ methodNames[source.weights[row.asset].adapter]
                  }}{{ source.weights[row.asset].ema ? ' · EMA' : '' }}
                </span>
              </span>
              <span v-else class="weight-label" :title="row.file?.path">
                <strong>
                  {{ row.file ? tx('第 {0} 步', row.file.step) : tx('历史权重 {0}', row.ordinal) }}
                </strong>
                <span v-if="row.file" class="method" :class="{ ema: row.file.ema }">
                  {{ row.file.ema ? 'EMA' : tx('普通') }}
                </span>
              </span>
              <button
                v-if="canCopy && row.file && !starred && !missing?.includes(row.file)"
                class="transfer"
                :title="tx('复制该权重到 ComfyUI 目录')"
                :aria-label="
                  tx('复制第 {0} 步{1}权重到 ComfyUI', row.file.step, row.file.ema ? ' EMA' : tx('普通'))
                "
                @click="$emit('transfer', row.file)"
              >
                <FolderOutput :size="14" />
                {{ tx('复制权重') }}
              </button>
            </th>
            <td
              v-for="(index, col) in row.cells"
              :key="matrix.strengths[col]"
              :data-strength="matrix.strengths[col]"
            >
              <slot name="cell" :index="index" />
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
<style scoped>
.matrix-body {
  --row-header: 114px;
  --min-cell: 180px;
  --matrix-space: max(195px, calc(100cqh - 165px));
  --cell-cap: clamp(126px, calc((var(--matrix-space) - var(--head) - 40px) / 2), 350px);
  --head: 40px;
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  column-gap: 16px;
  row-gap: 16px;
  min-height: 0;
  min-width: 0;
  color: var(--fg);
  font-size: 13px;
}
.one-row {
  --cell-cap: min(500px, calc(var(--matrix-space) - var(--head) - 20px));
}
.has-base {
  /* Match the reference width to one strength column, excluding the row label and gap. */
  grid-template-columns:
    max(var(--min-cell), calc((100% - var(--row-header) - 16px) / (var(--cols) + 1)))
    minmax(0, 1fr);
}
.has-base:where(:not(.one-row)) {
  --matrix-space: max(195px, calc(100cqh - 50px));
}
.base-only {
  grid-template-columns: minmax(0, 1fr);
}
aside {
  min-width: 0;
  border-radius: var(--radius-menu);
  overflow: hidden;
  border: 1px solid var(--line);
  background: var(--surface);
  align-self: start;
}
.ref-heading {
  border-radius: var(--radius-menu) var(--radius-menu) 0 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: var(--head);
  border-bottom: 1px solid var(--line);
  padding: 0 13px;
  background: var(--raised);
}
.ref-heading span {
  font-weight: 600;
  color: var(--muted);
}
.ref-image {
  padding: 7px;
  max-width: 100%;
}
.conditions {
  padding: 10px 14px;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px 20px;
}
.prompt-line {
  display: flex;
  align-items: baseline;
  flex: 1 1 230px;
  min-width: 0;
  gap: 10px;
}
.prompt-line strong {
  font-weight: 500;
  color: var(--muted);
  flex: none;
}
.prompt-text {
  min-width: 0;
  max-height: 5.5em;
  overflow: auto;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  user-select: text;
}
dl,
dl div {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  margin: 0;
  gap: 4px 18px;
}
dl div {
  gap: 6px;
}
dt {
  color: var(--muted);
}
dd {
  margin: 0;
  font-weight: 600;
  user-select: text;
  overflow-wrap: anywhere;
}
.has-base:where(:not(.one-row)) .conditions {
  border-top: 1px solid var(--line);
  padding: 14px;
}
.has-base:where(:not(.one-row)) .prompt-line {
  align-items: stretch;
  flex-flow: column;
  gap: 4px;
}
.has-base:where(:not(.one-row)) dl {
  width: 100%;
  display: grid;
  gap: 8px;
  border-top: 1px solid var(--line);
  padding-top: 12px;
  margin-top: 4px;
}
.has-base:where(:not(.one-row)) dl div {
  justify-content: space-between;
}
.base-only aside {
  display: grid;
  grid-template-columns: minmax(160px, 26%) 1fr;
}
.base-only .conditions {
  border-top: 0;
  border-left: 1px solid var(--line);
  align-content: start;
}
.matrix-scroll {
  border-radius: var(--radius-menu);
  align-self: start;
  max-width: 100%;
  max-height: var(--matrix-space);
  overflow: auto;
  overscroll-behavior-x: contain;
  isolation: isolate;
  border: 1px solid var(--line);
  scroll-padding-top: var(--head);
  scroll-padding-left: var(--row-header);
  background: var(--surface);
}
.trial-matrix {
  width: 100%;
  min-width: calc(var(--row-header) + var(--cols) * var(--min-cell));
  table-layout: fixed;
  border-collapse: separate;
  border-spacing: 0;
}
th,
td {
  padding: 7px;
  vertical-align: middle;
  border: 0 solid var(--line);
  border-right-width: 1px;
  border-bottom-width: 1px;
}
tr > :last-child {
  border-right-width: 0;
}
tbody tr:last-child > * {
  border-bottom-width: 0;
}
th {
  position: sticky;
  font-weight: 500;
  color: var(--muted);
  text-align: center;
  overflow-wrap: anywhere;
}
thead th {
  height: var(--head);
  top: 0;
  z-index: 2;
  background: var(--raised);
}
thead th:first-child,
tbody th {
  width: var(--row-header);
  left: 0;
}
thead th:first-child {
  z-index: 3;
}
thead b {
  margin-left: 4px;
  color: var(--a);
  font-size: 15px;
  font-weight: 650;
}
tbody th {
  z-index: 1;
  color: var(--fg);
  background: var(--panel);
}
.local-name {
  overflow-wrap: anywhere;
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 4;
  overflow: hidden;
  max-width: 100%;
  white-space: normal;
  font-size: 13px;
}
.weight-label {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  font-size: 14px;
}
.method {
  display: inline-block;
  border-radius: var(--radius-sm);
  color: var(--muted);
  background: var(--raised);
  border: 1px solid var(--line);
  padding: 1px 8px;
  font-weight: 600;
  font-size: 12px;
}
.method.ema {
  background: var(--selection-bg);
  color: var(--selection-fg);
  border-color: var(--selection-bg);
}
.transfer {
  margin-top: 12px;
  padding: 4px;
  font-size: 12px;
  color: var(--a);
  gap: 4px;
}
tbody tr:focus-within th,
tbody tr:hover th {
  background: var(--raised);
}
@media (min-width: 811px) and (min-height: 681px) {
  .has-base.one-row aside {
    display: contents;
  }
  .one-row .reference,
  .has-base.one-row .conditions {
    border: 1px solid var(--line);
    border-radius: var(--radius-menu);
    background: var(--surface);
  }
  .has-base.one-row .conditions {
    grid-column: 1 / -1;
    grid-row: 2;
  }
}
@media (max-width: 810px), (max-height: 680px) {
  .matrix-body {
    grid-template-columns: minmax(0, 1fr);
    gap: 8px;
    --row-header: 96px;
    --min-cell: 146px;
    --head: 34px;
  }
  .has-base aside {
    display: grid;
    grid-template-columns: 124px minmax(0, 1fr);
  }
  .ref-heading {
    height: 28px;
    padding: 0 6px;
    font-size: 12px;
  }
  .ref-image {
    padding: 4px;
    --cell-cap: 88px;
  }
  .has-base .conditions {
    border-top: 0;
    border-left: 1px solid var(--line);
    padding: 8px 12px;
    align-content: center;
  }
  .has-base .prompt-line {
    flex-flow: row;
    gap: 7px;
  }
  .has-base dl {
    display: flex;
    margin-top: 0;
    padding-top: 6px;
    gap: 3px 14px;
  }
  .has-base {
    --matrix-space: max(194px, calc(100cqh - 200px));
  }
  .matrix-body:not(.one-row) {
    --cell-cap: clamp(104px, calc((var(--matrix-space) - var(--head) - 24px) / 2), 285px);
  }
  .conditions {
    font-size: 12px;
  }
  th,
  td {
    padding: 4px;
  }
  .transfer {
    font-size: 11px;
  }
}
@media (max-width: 640px) {
  .has-base {
    --matrix-space: max(192px, calc(100cqh - 226px));
  }
}
@media (max-width: 480px) {
  .matrix-body {
    --row-header: 82px;
    --min-cell: 125px;
  }
  .has-base aside {
    grid-template-columns: 102px minmax(0, 1fr);
  }
  .has-base .conditions {
    padding: 6px 8px;
  }
  .has-base .prompt-line {
    flex-wrap: wrap;
  }
  .weight-label {
    font-size: 12px;
  }
  .transfer {
    padding: 2px;
    gap: 2px;
  }
  .prompt-text {
    max-height: 3em;
  }
}
</style>
