<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, inject, onBeforeUnmount, ref } from 'vue'
import { frameTask } from '../frame'
import { gripZoom } from './gripZoom'

const props = defineProps<{
  side: 'left' | 'right' | 'top' | 'corner' | 'bottom' | 'edge'
  pitch?: number
  label: string
  value: number
  min: number
  max: number
}>()
const emit = defineEmits<{
  preview: [value?: number]
  change: [value: number]
  reset: []
}>()
const active = ref(false)
const divider = computed(() => ['left', 'right', 'top'].includes(props.side))
const unit = computed(() => (props.side === 'corner' ? '%' : props.side === 'bottom' ? tx(' 行') : ' px'))
const action = computed(() =>
  props.side !== 'bottom'
    ? tx('双击恢复默认')
    : props.value === props.max
      ? tx('双击恢复默认高度')
      : tx('双击显示全部'),
)
type Gesture = {
  el: HTMLElement
  pointer: number
  x: number
  y: number
  value: number
  dx: number
  dy: number
  min: number
  max: number
}
let drag: Gesture | undefined
const inverseZoom = inject(gripZoom, undefined)
const preview = frameTask<number>((value) => emit('preview', value))
let next = 0
function limit(n: number, { min, max }: Pick<Gesture, 'min' | 'max'> = props) {
  return Math.max(min, Math.min(max, Math.round(n)))
}

function start(e: PointerEvent) {
  if (drag || !e.isPrimary || e.button !== 0) return
  const el = e.currentTarget as HTMLElement
  let dx = props.side === 'left' ? -1 : 1,
    dy = 0
  if (props.side === 'top') {
    dx = 0
    dy = -1
  } else if (props.side === 'bottom' || props.side === 'edge') {
    const card = el.parentElement!
    const scale = card.getBoundingClientRect().width / card.offsetWidth
    if (props.side === 'edge') dx = 1 / scale
    else {
      dx = 0
      dy = 1 / (scale * props.pitch!)
    }
  } else if (props.side === 'corner') {
    // Project motion onto the visible diagonal. The measured rectangle
    // already includes both the canvas zoom and the card's current scale.
    const { width, height } = el.parentElement!.getBoundingClientRect()
    const ratio = props.value / Math.max(1, width * width + height * height)
    dx = width * ratio
    dy = height * ratio
  }
  el.setPointerCapture(e.pointerId)
  next = props.value
  // Adjacent panes may use spare room as we drag. Keep the initial range
  // so reversing direction can always return to the original position.
  drag = {
    el,
    pointer: e.pointerId,
    x: e.clientX,
    y: e.clientY,
    value: next,
    dx,
    dy,
    min: props.min,
    max: props.max,
  }
  window.addEventListener('blur', cancel)
  window.addEventListener('resize', cancel)
  window.addEventListener('keydown', interrupt, true)
}
function move(e: PointerEvent) {
  if (!drag || e.pointerId !== drag.pointer) return
  const x = e.clientX - drag.x,
    y = e.clientY - drag.y
  if (!active.value && Math.hypot(x, y) < 3) return
  const value = limit(drag.value + x * drag.dx + y * drag.dy, drag)
  if (next === value) return
  next = value
  active.value = true
  preview.schedule(next)
}
function cancel() {
  if (!drag) return
  const { el, pointer } = drag
  drag = undefined
  if (el.hasPointerCapture(pointer)) el.releasePointerCapture(pointer)
  window.removeEventListener('blur', cancel)
  window.removeEventListener('resize', cancel)
  window.removeEventListener('keydown', interrupt, true)
  preview.cancel()
  if (active.value) emit('preview')
  active.value = false
}
function end(e: PointerEvent) {
  if (!drag || e.pointerId !== drag.pointer) return
  move(e)
  const changed = drag.value !== next
  cancel()
  if (changed) emit('change', next)
}
function lost(e: PointerEvent) {
  if (e.pointerId === drag?.pointer) cancel()
}
function interrupt(e: KeyboardEvent) {
  if (e.key === 'Escape') {
    e.preventDefault()
    e.stopPropagation()
    cancel()
  } else if (e.ctrlKey || e.metaKey || ['Delete', 'Backspace', 'Tab'].includes(e.key)) cancel()
}
function keyboard(e: KeyboardEvent) {
  if (drag || e.altKey || e.metaKey || e.ctrlKey) return
  if ([' ', 'Delete', 'Backspace'].includes(e.key)) {
    e.preventDefault()
    e.stopPropagation()
    return
  }
  if (!['Enter', 'Home', 'End', 'ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown'].includes(e.key)) return
  e.stopPropagation()
  e.preventDefault()
  if (props.side === 'bottom' && e.key !== 'Enter') {
    const up = e.key === 'ArrowUp' || e.key === 'ArrowLeft'
    const rows = e.key === 'Home' ? 0 : e.key === 'End' ? props.max : limit(props.value + (up ? -1 : 1))
    if (rows !== props.value) emit('change', rows)
    return
  }
  const corner = props.side === 'corner'
  if (e.key === 'Enter' || e.key === 'Home') {
    emit('reset')
    return
  }
  const vertical = props.side === 'top'
  if (vertical && e.key === 'End') {
    if (props.value !== props.max) emit('change', props.max)
    return
  }
  const decrease = (!vertical && e.key === 'ArrowLeft') || ((corner || vertical) && e.key === 'ArrowDown')
  const increase = (!vertical && e.key === 'ArrowRight') || ((corner || vertical) && e.key === 'ArrowUp')
  if (!decrease && !increase) return
  const sign = decrease === (props.side === 'left') ? 1 : -1
  const value = limit(props.value + sign * (e.shiftKey ? 1 : corner ? 5 : 10))
  if (value !== props.value) emit('change', value)
}
onBeforeUnmount(cancel)
</script>
<template>
  <div
    :class="['resize-grip', 'nodrag', side, { active }]"
    :style="inverseZoom ? { '--inverse-zoom': inverseZoom } : undefined"
    :role="divider ? 'separator' : 'slider'"
    :aria-orientation="['corner', 'edge', 'top'].includes(side) ? 'horizontal' : 'vertical'"
    :aria-label="label"
    :aria-valuemin="min"
    :aria-valuemax="max"
    :aria-valuenow="value"
    :aria-valuetext="value + unit"
    :title="tx('{0} · 拖动调整，{1}', label, action)"
    tabindex="0"
    @pointerdown.stop="start"
    @pointermove.stop="move"
    @pointerup.stop="end"
    @pointercancel.stop="lost"
    @lostpointercapture="lost"
    @dblclick.stop.prevent="emit('reset')"
    @contextmenu.stop.prevent
    @keydown="keyboard"
  >
    <span v-if="active" aria-hidden="true">{{ value }}{{ unit }}</span>
  </div>
</template>
<style scoped>
.resize-grip {
  position: absolute;
  z-index: 4;
  touch-action: none;
  user-select: none;
  -webkit-app-region: no-drag;
  app-region: no-drag;
  color: var(--thumb);
  --grip-size: clamp(0.4, calc(var(--inverse-zoom, 1) * var(--inverse-card, 1)), 2.35);
}
.resize-grip::before {
  border-radius: var(--radius-xs);
}
.resize-grip:is(.corner, .bottom, .edge) {
  opacity: var(--grip-opacity);
  transition: opacity 120ms ease;
}
:is(.block:hover, .block:focus-within, .block.chosen) .resize-grip,
.resize-grip:is(:hover, :focus-visible, .active) {
  opacity: 1;
}
@media (pointer: coarse) {
  .resize-grip:is(.corner, .bottom, .edge) {
    opacity: 1;
  }
}
.resize-grip:is(.left, .right) {
  inset-block: 6px;
  width: 7px;
  cursor: col-resize;
  display: grid;
  place-items: center;
}
.right {
  left: calc(100% - 3px);
}
.left {
  right: calc(100% - 3px);
}
.resize-grip:is(.left, .right)::before {
  content: '';
  width: 3px;
  height: 32px;
  background: currentColor;
  transition:
    height 130ms var(--ease),
    background-color 130ms;
}
.resize-grip:is(:hover, :focus-visible, .active) {
  color: var(--a);
  outline: none;
}
.resize-grip:is(.left, .right):is(:hover, :focus-visible, .active)::before {
  height: 56px;
}
.resize-grip:is(.left, .right):is(:hover, :focus-visible, .active)::after {
  content: '';
  position: absolute;
  inset-block: 0;
  width: 1px;
  background: currentColor;
}
.corner {
  cursor: nwse-resize;
  width: 20px;
  height: 20px;
  right: -1px;
  bottom: -1px;
  transform-origin: 0 0;
  transform: translate(100%, 100%)
    scale(clamp(0.4, calc(var(--inverse-zoom, 1) * var(--inverse-card)), 3.5)) translate(-8px, -8px);
}
.corner::before {
  content: '';
  position: absolute;
  inset: -3px 14px 14px -3px;
  background: linear-gradient(
    135deg,
    transparent 42%,
    currentColor 42% 52%,
    transparent 52% 66%,
    currentColor 66% 76%,
    transparent 76%
  );
}
.corner:is(:hover, :focus-visible, .active)::before {
  box-shadow:
    0 0 0 1px var(--surface),
    0 0 0 2px currentColor;
  background-color: var(--raised);
}
span {
  position: absolute;
  pointer-events: none;
  background: var(--klein);
  color: white;
  padding: 4px 8px;
  border-radius: var(--radius-sm);
  font: 12px var(--mono);
  white-space: nowrap;
  bottom: 20px;
  right: 16px;
}
.resize-grip:is(.left, .right) span {
  bottom: auto;
  top: 50%;
  translate: 0 -50%;
}
.right span {
  left: 16px;
  right: auto;
}
.resize-grip.top {
  inset: -5px 6px auto;
  cursor: row-resize;
  height: 10px;
  display: grid;
  place-items: center;
}
.top::before {
  width: 52px;
  height: 3px;
  transition: width 130ms var(--ease);
}
.top:is(:hover, :focus-visible, .active)::before {
  width: 84px;
}
.top:is(:hover, :focus-visible, .active)::after {
  content: '';
  position: absolute;
  width: 100%;
  height: 1px;
  background: currentColor;
}
.top span {
  right: auto;
  bottom: 12px;
}
.top::before,
.bottom::before,
.edge::before {
  content: '';
  background: currentColor;
  box-shadow: 0 0 0 1px var(--surface);
}
.bottom {
  cursor: ns-resize;
  width: 46px;
  height: 11px;
  left: 50%;
  bottom: -1px;
  display: grid;
  place-items: center;
  transform: translate(-50%, 50%) scale(var(--grip-size)) translateY(2px);
}
.bottom::before {
  width: 26px;
  height: 3px;
  transition: width 130ms var(--ease);
}
.bottom:is(:hover, :focus-visible, .active)::before {
  width: 42px;
}
.bottom span {
  right: auto;
  bottom: 16px;
}
.edge {
  cursor: ew-resize;
  z-index: 1;
  width: 11px;
  height: 40px;
  display: grid;
  place-items: center;
  top: max(99px, calc(var(--card-height) * 0.64));
  right: -1px;
  transform: translate(50%, -50%) scaleX(var(--grip-size));
}
.edge::before {
  width: 3px;
  height: 24px;
  transition: height 130ms var(--ease);
}
.edge:is(:hover, :focus-visible, .active)::before {
  height: 36px;
}
.edge span {
  top: 50%;
  bottom: auto;
  transform: translateY(-50%) scaleY(var(--grip-size));
}
@media (pointer: coarse) {
  .resize-grip:is(.left, .right) {
    width: 14px;
  }
  .bottom {
    height: 20px;
    transform: translate(-50%, 70%);
  }
  .edge {
    width: 17px;
  }
  .corner {
    width: 28px;
    height: 28px;
  }
  .corner::before {
    inset: 0 17px 17px 0;
  }
}
</style>
