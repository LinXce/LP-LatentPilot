<script setup lang="ts">
import { hints } from '../flow/hints'
import { computed } from 'vue'
import Observation from '../run/Observation.vue'
import { ChevronDown, ChevronRight, Folder, ChevronsRight, ChevronUp } from '@lucide/vue'
import { specs, roots } from '../client'
import type { Block } from '../flow/types'
import { doc, patch, jump, readonly, edit } from '../flow/editor'
import { color, height, icons, width, socketY } from '../flow/visual'
import { quick, display, label } from '../flow/labels'
import { fieldsFor, shortKey, setField } from '../flow/fields'
const props = defineProps<{ n: Block; chosen: boolean; active: boolean; compact: boolean }>()
const n = computed(() => props.n)
const spec = computed(() => specs.value[n.value.kind])
const title = computed(() => n.value.label || spec.value?.title || n.value.kind)
const training = computed(() => n.value.kind === 'train')
const warnings = computed(() => hints(doc.value, n.value, spec.value, fieldsFor(n.value)))
const rows = computed(() => {
  if (spec.value?.version !== n.value.version) return []
  const fields = fieldsFor(n.value)
  return (quick[n.value.kind] ?? [])
    .map((k) => {
      const key = shortKey(n.value, k),
        field = fields[key],
        v = n.value.params[key] ?? field?.default
      const path = !!field?.path
      const text =
        path && v ? (roots.value.find((x) => x.ref === v)?.name ?? String(v).split('/').at(-1)) : display(v)
      const short = key === 'runtime.compute_mode' && v === 'fast_int8' ? 'INT8 加速' : text
      return { key, field, v, path, text, short }
    })
    .filter((row) => row.field)
})
function openField(key: string) {
  jump(n.value.id, key)
}
function chooseTarget() {
  edit({ target: n.value.id })
  jump(n.value.id)
}
</script>
<template>
  <article
    :data-node="n.id"
    :class="['block', n.kind, { chosen, active, compact, folded: n.folded }]"
    :style="{
      '--tint': color(n.kind),
      width: width(n) + 'px',
      height: height(n) + 'px',
      transform: 'translate(' + n.x + 'px,' + n.y + 'px)',
    }"
    tabindex="0"
    @keydown.enter.self="jump(n.id)"
    @dblclick.stop="jump(n.id)"
  >
    <header>
      <component :is="icons[n.kind] || icons.unknown" :size="19" />
      <strong>{{ title }}</strong>
      <button
        v-if="warnings.length"
        class="count"
        :title="warnings.map((h) => h.message).join('，')"
        :aria-label="warnings[0].message"
        @click="openField(warnings[0].field || '')"
      >
        {{ warnings.length }}
      </button>
      <button
        v-if="!compact"
        aria-label="折叠或展开节点"
        :disabled="readonly"
        @click="patch(n.id, { folded: !n.folded })"
      >
        <component :is="n.folded ? ChevronDown : ChevronUp" :size="15" />
      </button>
    </header>
    <template v-for="side in ['in', 'out'] as const" :key="side">
      <button
        v-for="(s, i) in side === 'in' ? spec?.inputs : spec?.outputs"
        :key="s.id"
        :class="['pin', side]"
        :style="{ top: socketY(n, side, i) + 'px', '--wire': color(s.id) }"
        :aria-label="title + ' ' + s.label + (side === 'in' ? ' 输入' : ' 输出')"
        :data-pin="s.id"
        :data-owner="n.id"
        :data-side="side"
      >
        <span v-if="!compact && !n.folded">
          {{ s.label }}
          <b v-if="side === 'in' && s.required">*</b>
        </span>
      </button>
    </template>
    <template v-if="!n.folded && !compact">
      <template v-if="training">
        <div class="train-meta">
          <button v-for="r in rows.slice(0, 2)" :key="r.key" @click="openField(r.key)">
            <small>{{ label(r.key) }}</small>
            <b>{{ r.text }}</b>
          </button>
        </div>
        <button class="target" :disabled="readonly" @click="chooseTarget">
          <i :class="{ lit: doc.target === n.id }"></i>
          {{ doc.target === n.id ? '当前训练目标' : '设为训练目标' }}
          <ChevronsRight :size="15" />
        </button>
      </template>
      <div v-else-if="rows.length" :class="['properties', { top: !spec?.inputs.length }]">
        <button
          v-for="r in rows.slice(0, spec?.inputs.length ? 2 : 3)"
          :key="r.key"
          class="prop"
          :title="String(r.text ?? '')"
          @click="typeof r.v === 'boolean' ? setField(n, r.key, !r.v) : openField(r.key)"
        >
          <span>{{ label(r.key) }}</span>
          <i v-if="typeof r.v === 'boolean'" :class="['toggle', { on: r.v }]"></i>
          <template v-else>
            <b :class="{ missing: r.path && !r.text }">{{ r.short || (r.path ? '选择目录' : '未设置') }}</b>
            <component :is="r.path ? Folder : ChevronRight" :size="13" />
          </template>
        </button>
      </div>
      <Observation v-else-if="['chart', 'artifacts', 'gallery'].includes(n.kind)" :node="n" />
      <div v-else class="observe">
        {{ spec && n.version === spec.version ? '等待运行数据' : '未知节点或版本' }}
      </div>
    </template>
  </article>
</template>
