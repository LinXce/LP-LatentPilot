<script setup lang="ts">
import { grouped, groupScope } from '../flow/valueLinks'
import { fallback, inheritedKeys } from '../flow/groupValues'
import { hints } from '../flow/hints'
import { computed } from 'vue'
import Observation from '../run/Observation.vue'
import { comparisonNode } from '../run/state'
import { branchIndex } from '../flow/branches'
import InlineField from './InlineField.vue'
import {
  ChevronDown,
  ChevronRight,
  Folder,
  ChevronsRight,
  ChevronUp,
  UnfoldHorizontal,
  FoldHorizontal,
  ScanEye,
} from '@lucide/vue'
import { specs, roots, online, snapshot } from '../client'
import { ranges } from '../flow/layers'
import { providers, providerFor } from '../flow/valueLinks'
import { isSize, sizeKey } from '../flow/size'
import { parts } from '../flow/modules'
import { toggleParts } from '../flow/moduleActions'
import { canPreview, preflight, previewFor, reopenPreview } from '../flow/preflight'
import type { Block } from '../flow/types'
import { doc, patch, jump, readonly, edit } from '../flow/editor'
import { color, height, icons, width, socketY } from '../flow/visual'
import { quick, display, label, megapixels } from '../flow/labels'
import { fieldsFor, shortKey, setField, enabled } from '../flow/fields'
const props = defineProps<{
  n: Block
  chosen: boolean
  active: boolean
  compact: boolean
  wireTypes?: { side: string; types: string[] }
}>()
const n = computed(() => props.n)
const spec = computed(() => specs.value[n.value.kind])
const title = computed(() => n.value.label || spec.value?.title || n.value.kind)
const training = computed(() => n.value.kind === 'train')
const preview = computed(() => (n.value.kind === 'preview' ? previewFor(n.value.id) : undefined))
const modules = computed(() => parts(doc.value, n.value, specs.value))
const expanded = computed(() => modules.value.every((p) => p.source))
const connected = computed(() => new Set(modules.value.filter((p) => p.source).map((p) => p.kind)))
const shared = computed(() => providers(doc.value, n.value))
const ownerFor = (key: string) => {
  const owner = modules.value.find((p) => p.source && p.fields.includes(key))?.source ?? n.value
  return providerFor(owner === n.value ? shared.value : providers(doc.value, owner), key) ?? owner
}
const warnings = computed(() => hints(doc.value, n.value, spec.value, fieldsFor(n.value)))
const rows = computed(() => {
  if (spec.value?.version !== n.value.version) return []
  const fields = fieldsFor(n.value)
  const keys =
    n.value.kind === 'value'
      ? Object.keys(n.value.params)
      : n.value.kind === 'subset' && ownerFor('data.validation_only').params['data.validation_only']
        ? ['data.directory', 'data.caption_format', 'data.validation_only']
        : n.value.kind === 'caption' && n.value.params['data.caption_format'] === 'fixed'
          ? ['data.caption_format', 'data.fixed_caption', 'data.prefix']
          : (quick[n.value.kind] ?? [])
  return keys
    .filter((k) => !grouped(doc.value, n.value) || !groupScope.includes(k))
    .map((k) => {
      const key = isSize(k) ? sizeKey(ownerFor(k).params) : shortKey(n.value, k),
        field = fields[key],
        v =
          ownerFor(key).params[key] ??
          (n.value.kind === 'layer_group' && inheritedKeys.includes(key)
            ? fallback(doc.value, n.value, key, snapshot.value)
            : field?.default)
      const path = !!field?.path
      const text =
        path && v ? (roots.value.find((x) => x.ref === v)?.name ?? String(v).split('/').at(-1)) : display(v)
      const short =
        key.endsWith('.blocks') && Array.isArray(v)
          ? ranges(v as number[]) || '全部层'
          : key === 'runtime.compute_mode' && v === 'fast_int8'
            ? 'INT8 加速'
            : text
      return { key, field, v, path, text, short }
    })
    .filter(
      (row) =>
        row.field &&
        (ownerFor(row.key).kind === 'value' ||
          enabled(row.key, ownerFor(row.key).params, ownerFor(row.key).kind)),
    )
})
function openField(key: string) {
  jump(ownerFor(key).id, key)
}
function chooseTarget() {
  edit({ target: n.value.id })
  jump(n.value.id)
}
</script>
<template>
  <article
    :data-node="n.id"
    :title="compact ? '双击放大节点查看和编辑参数' : undefined"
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
        v-if="modules.length && !compact && !readonly"
        class="split"
        :title="expanded ? '合并组件' : '拆分组件'"
        :aria-label="expanded ? '合并组件' : '拆分组件'"
        @click="toggleParts(n, expanded)"
      >
        <component :is="expanded ? FoldHorizontal : UnfoldHorizontal" :size="15" />
      </button>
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
        :class="[
          'pin',
          side,
          {
            part: s.module || (s.id === 'value' && side === 'in'),
            plugged: s.id === 'value' ? shared.size > 0 : connected.has(s.id),
            suggested: wireTypes?.side === side && s.types.some((t) => wireTypes?.types.includes(t)),
          },
        ]"
        :title="s.label + (side === 'in' ? ' 输入' : ' 输出')"
        :style="{ top: socketY(n, side, i, s.id) + 'px', '--wire': color(s.id) }"
        :aria-label="title + ' ' + s.label + (side === 'in' ? ' 输入' : ' 输出')"
        :data-pin="s.id"
        :data-owner="n.id"
        :data-side="side"
      >
        <span v-if="!compact && !n.folded && (s.id !== 'value' || side !== 'in')">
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
      <div v-else-if="rows.length" class="properties">
        <template v-for="r in rows.slice(0, height(n) >= 208 ? 3 : 2)" :key="r.key">
          <InlineField
            v-if="
              (isSize(r.key) ||
                spec?.module ||
                n.kind === 'value' ||
                n.kind === 'new_lora' ||
                (n.kind === 'layer_group' && (r.field.choices.length || r.key in n.params))) &&
              ownerFor(r.key) === n &&
              (r.field.choices.length || r.field.type === 'int' || r.field.type === 'float')
            "
            :node="n"
            :name="r.key"
            :field="r.field"
            @open="openField(r.key)"
          />
          <button
            v-else
            class="prop"
            :title="String(r.text ?? '')"
            :class="{ provided: ownerFor(r.key) !== n }"
            @click="
              typeof r.v === 'boolean' && ownerFor(r.key) === n
                ? setField(n, r.key, !r.v)
                : openField(r.key)
            "
          >
            <span>
              {{ label(r.key) }}
              <template v-if="r.key === 'data.resolution'">· ≈{{ megapixels(Number(r.v)) }}</template>
            </span>
            <i v-if="typeof r.v === 'boolean'" :class="['toggle', { on: r.v }]"></i>
            <template v-else>
              <b :class="{ missing: r.path && !r.text }">
                {{
                  r.short || (spec?.module?.host === 'model' ? '自动查找' : r.path ? '选择目录' : '未设置')
                }}
              </b>
              <component :is="r.path ? Folder : ChevronRight" :size="13" />
            </template>
          </button>
        </template>
      </div>
      <div v-else-if="n.kind === 'comparison'" class="properties">
        <span class="prop">
          {{ branchIndex(doc).incoming.get(n.id)?.length ?? 0 }} 个分支 · 指标与提交参数
        </span>
        <button class="prop" @click="comparisonNode = n.id">
          对比运行记录
          <ChevronsRight :size="15" />
        </button>
      </div>
      <div v-else-if="['statistics', 'plan_preview'].includes(n.kind)" class="properties">
        <div class="sample-placeholder">
          <ScanEye :size="20" />
          <span>{{ n.kind === 'statistics' ? '分辨率 · 重复图 · Token' : '微批 · 更新次数 · 用时' }}</span>
        </div>
        <button
          class="outline"
          :disabled="!online || readonly || !!warnings.length"
          @click="preflight(n.kind, n.id)"
        >
          {{ n.kind === 'statistics' ? '统计数据集' : '预览训练计划' }}
        </button>
      </div>
      <div v-else-if="n.kind === 'preview'" class="properties">
        <button
          v-if="preview?.examples"
          class="sample-strip"
          title="查看上次预览"
          @click="reopenPreview(n.id)"
        >
          <img
            v-for="(item, i) in preview.examples.slice(0, 3)"
            :key="i"
            :alt="item.name"
            :src="'data:image/jpeg;base64,' + item.jpeg"
          />
        </button>
        <div v-else class="sample-placeholder">
          <ScanEye :size="24" />
          <span>{{ warnings.length ? '请先连接「数据集处理」' : '检查裁剪、翻转与文本标签' }}</span>
        </div>
        <button
          class="outline"
          :disabled="!canPreview || readonly || !!warnings.length"
          @click="preflight('preview', n.id)"
        >
          {{ preview ? '刷新预览' : '预览处理结果' }}
        </button>
      </div>
      <Observation v-else-if="['chart', 'artifacts', 'gallery'].includes(n.kind)" :node="n" />
      <div v-else class="observe">
        {{ spec && n.version === spec.version ? '等待运行数据' : '未知节点或版本' }}
      </div>
    </template>
  </article>
</template>
