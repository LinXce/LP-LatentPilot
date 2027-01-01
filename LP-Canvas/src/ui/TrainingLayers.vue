<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { methodNames } from '../flow/methods.ts'
import { computed, ref, shallowRef } from 'vue'
import { ranges } from '../flow/layers'
import { loraName } from '../flow/adapterMode'
import { butterflySummary, layerMatrix, type LayerReport, type LayerRange } from '../flow/trainingReport'

const props = defineProps<{ plan: LayerReport }>()
const matrix = computed(() => layerMatrix(props.plan))
type Cell = ReturnType<typeof layerMatrix>['rows'][number]['cells'][number]
const selected = shallowRef<Cell>()
const highlighted = ref<number>()
const open = ref(props.plan.ranges.length > 1)
const colors = ['var(--a)', '#078278', '#b26209', '#8259c7', '#bc436e']
const swatch = (id: number) => colors[(id + colors.length - 1) % colors.length]
const fmt = (n: number) => String(+n.toPrecision(6))
const groupName = (g: LayerRange) =>
  !g.index
    ? tx('共享调制层')
    : g.block_ratio != null
      ? tx('分组 {0} · 层倍率 × {1}', g.group_index, g.block_ratio)
      : props.plan.ranges.length > 1
        ? tx('分组 {0}', g.group_index ?? g.index)
        : tx('训练层')
function active(layer: number, name: string) {
  const stage = props.plan.stage
  return (
    !stage || ((!stage.blocks.length || stage.blocks.includes(layer)) && stage.projections.includes(name))
  )
}
function trainedInStage(g: LayerRange) {
  return (
    !props.plan.stage ||
    (g.index === 0
      ? props.plan.stage.modulation
      : g.blocks.some((i) => g.projections.some((p) => active(i, p.name))))
  )
}
const describe = (cell: Cell) => {
  const fields = [tx('第 {0} 层', cell.layer), cell.name]
  if (cell.group && cell.projection) {
    fields.push(groupName(cell.group), tx('{0} 个参数', cell.projection.trainable.toLocaleString()))
    if (cell.projection.stages)
      fields.push(
        tx(
          '块大小 {0} · {1} 级 · 每级 {2} 组',
          cell.projection.block_size,
          cell.projection.stages,
          cell.projection.block_count,
        ),
      )
    if (cell.projection.factor) fields.push(tx('分解因子 {0}', cell.projection.factor))
    if (!active(cell.layer, cell.name)) fields.push(tx('本段冻结'))
    else fields.push(tx('学习率 {0}', fmt(cell.group.next_lr)))
  } else fields.push(tx('冻结'))
  return fields.join(' · ')
}
function pick(cell: Cell) {
  selected.value = cell
  highlighted.value = undefined
}
function toggle(group: LayerRange) {
  highlighted.value = highlighted.value === group.index ? undefined : group.index
  selected.value = undefined
}
function move(event: KeyboardEvent, cell: Cell) {
  const dir = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[event.key]
  if (!dir) return
  event.preventDefault()
  const dest = matrix.value.rows[cell.row + dir[1]]?.cells[cell.layer + dir[0]]
  if (!dest) return
  pick(dest)
  ;(event.currentTarget as HTMLElement)
    .closest('table')
    ?.querySelector<HTMLElement>(`[data-pos="${dest.row}-${dest.layer}"]`)
    ?.focus()
}
</script>
<template>
  <details class="layer-map" :open="open" @toggle="open = ($event.target as HTMLDetailsElement).open">
    <summary>
      {{
        tx(
          '训练范围 · {0} / {1} 层 · {2}',
          matrix.count,
          plan.depth,
          plan.method === 'lora'
            ? loraName(plan.dora_lr_ratio, plan.up_lr_ratio)
            : methodNames[plan.method],
        )
      }}
      <span v-if="plan.up_lr_ratio !== 1">{{ tx('+ 上投影 × {0}', plan.up_lr_ratio) }}</span>
    </summary>
    <div v-if="open" class="map-body">
      <p v-if="plan.stage">
        {{ tx('第 {0} 步属于第 {1} 段。浅色表示此段冻结的已选投影。', plan.next_step, plan.stage.index) }}
      </p>
      <div class="matrix-wrap">
        <table :aria-label="tx('训练层与投影')">
          <thead>
            <tr>
              <th scope="col">{{ tx('投影 / 层') }}</th>
              <th v-for="(_, i) in plan.depth" :key="i" scope="col">
                <span :class="{ hidden: i % 5 !== 0 && plan.depth > 16 }">{{ i }}</span>
              </th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in matrix.rows" :key="row.name">
              <th scope="row">{{ row.name }}</th>
              <td v-for="c in row.cells" :key="c.layer">
                <button
                  type="button"
                  :data-pos="c.row + '-' + c.layer"
                  :aria-label="describe(c)"
                  :title="describe(c)"
                  :tabindex="(selected ? selected === c : c.layer === 0 && c.row === 0) ? 0 : -1"
                  :aria-pressed="selected === c"
                  :class="{
                    dim:
                      (highlighted != null && highlighted !== c.group?.index) ||
                      (c.group && !active(c.layer, c.name)),
                  }"
                  :style="{ '--tone': c.group ? swatch(c.group.index) : 'var(--line)' }"
                  @keydown="move($event, c)"
                  @click="pick(c)"
                />
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="caption" aria-live="polite">
        <template v-if="selected">{{ describe(selected) }}</template>
        <template v-else-if="highlighted === 0">
          {{ tx('共享调制层独立于各层投影，参与全部时间步的调制。') }}
        </template>
        <template v-else-if="highlighted != null">
          {{ tx('已突出所选训练范围，再点一次显示全部。') }}
        </template>
        <template v-else>
          {{ tx('彩色方格参与训练。点格子查看参数，方向键移动。') }}
          <template v-if="plan.ranges.length > 1">{{ tx('点分组可单独突出对应范围。') }}</template>
        </template>
      </p>
      <div class="ranges">
        <button
          v-for="g in plan.ranges"
          type="button"
          :key="g.index"
          class="group-estimate"
          :aria-pressed="highlighted === g.index"
          :style="{ '--tone': swatch(g.index) }"
          :class="{ hit: selected?.group?.index === g.index }"
          @click="toggle(g)"
        >
          <span class="part">
            <strong>
              {{ groupName(g) }}
              <template v-if="g.blocks.length">{{ tx('· 第 {0} 层', ranges(g.blocks)) }}</template>
            </strong>
            <span>{{ tx('{0} 个参数', g.trainable.toLocaleString()) }}</span>
          </span>
          <span class="part">
            <span v-if="plan.method === 'boft'">
              {{ butterflySummary([g]) }}
              · {{ g.alpha ? tx('旋转约束 {0}', fmt(g.alpha)) : tx('无旋转约束') }}
            </span>
            <span v-else>
              {{
                tx(
                  '{0} · 缩放 {1}',
                  g.rank ? 'Rank ' + g.rank + ' · Alpha ' + fmt(g.alpha) : tx('完整第二矩阵'),
                  fmt(g.scale),
                )
              }}
            </span>
            <span>{{ tx('基础学习率 {0}', fmt(g.learning_rate)) }}</span>
          </span>
          <span v-if="!trainedInStage(g)" class="rates">
            {{ tx('第 {0} 步 · 本段冻结', plan.next_step) }}
          </span>
          <span v-else class="rates">
            {{
              tx(
                '第 {0} 步 · {1} {2}',
                plan.next_step,
                plan.up_lr_ratio !== 1 ? tx('下投影') : tx('学习率'),
                fmt(g.next_lr),
              )
            }}
            <template v-if="plan.up_lr_ratio !== 1">
              {{ tx('· 上投影 {0}', fmt(g.next_lr * plan.up_lr_ratio)) }}
            </template>
            <template v-if="plan.dora_lr_ratio">
              {{ tx('· 幅度 {0}', fmt(g.next_lr * plan.dora_lr_ratio)) }}
            </template>
          </span>
        </button>
      </div>
    </div>
  </details>
</template>
<style scoped>
.layer-map {
  border-block: 1px solid var(--line);
  margin: 8px 0;
  color: var(--fg);
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
summary {
  cursor: pointer;
  padding: 8px 0;
  font-weight: 600;
}
.map-body {
  min-width: 0;
  padding-bottom: 10px;
}
.matrix-wrap {
  overflow-x: auto;
  scroll-padding-inline-start: 100px;
  padding: 0 1px;
  max-width: 100%;
}
table {
  border-collapse: separate;
  border-spacing: 2px;
  width: 100%;
  font: 11px/1.35 var(--mono);
  color: var(--muted);
}
th {
  padding: 0;
  min-width: 11px;
  text-align: center;
  font-weight: 500;
}
thead th:not(:first-child) {
  position: relative;
  height: 16px;
}
thead th span {
  position: absolute;
  left: 50%;
  top: 0;
  transform: translateX(-50%);
}
tr > th:first-child {
  position: sticky;
  left: 0;
  z-index: 1;
  background: var(--surface);
  padding-right: 10px;
  text-align: left;
  white-space: nowrap;
  width: 1%;
}
td {
  padding: 0;
  min-width: 11px;
  max-width: 64px;
}
td button {
  background: var(--tone);
  display: block;
  min-width: 0;
  width: 100%;
  padding: 0;
  border: 0;
  height: 18px;
  box-shadow: none;
  min-height: 0;
  opacity: 0.92;
  border-radius: 1px;
}
td button.dim {
  opacity: 0.17;
}
td button:is(:hover, :focus-visible, [aria-pressed='true']) {
  outline: 2px solid var(--fg);
  outline-offset: -1px;
  opacity: 1;
}
.hidden {
  visibility: hidden;
}
.caption {
  font-size: 12px;
  color: var(--muted);
  line-height: 1.55;
  margin: 6px 0 10px;
  overflow-wrap: anywhere;
}
.ranges {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(265px, 100%), 1fr));
  gap: 6px;
  max-height: 288px;
  overflow-y: auto;
}
.group-estimate {
  padding: 7px 9px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-left: 4px solid var(--tone);
  display: grid;
  gap: 3px;
  text-align: left;
  color: var(--fg);
  font-size: 12px;
  line-height: 1.55;
  white-space: normal;
  min-width: 0;
  overflow-wrap: anywhere;
  height: auto;
  justify-content: stretch;
}
.group-estimate:is(.hit, :hover, [aria-pressed='true']) {
  background: var(--raised);
  border-color: var(--tone);
}
.part {
  display: flex;
  justify-content: space-between;
  gap: 1px 8px;
  flex-wrap: wrap;
}
.rates {
  color: var(--a);
}
</style>
