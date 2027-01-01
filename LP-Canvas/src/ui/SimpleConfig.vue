<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, nextTick, ref, watch } from 'vue'
import {
  ArrowLeft,
  Box,
  ChevronRight,
  Cpu,
  FolderOutput,
  Images,
  ListFilter,
  Plus,
  Share2,
  SlidersHorizontal,
  Star,
  Workflow,
} from '@lucide/vue'
import { activePage, doc, focus, jump, readonly } from '../flow/editor'
import { focusField } from '../flow/fieldIssues'
import { basicField, groupFor, steps, type SimpleStep } from '../flow/simpleConfig'
import { snapshot } from '../client'
import { motion } from '../theme'
import { attention, focusSetting, prepareOpen, runTarget, startOpen, targets } from './setup'
import { useBranchSettings, visibleSectionIndex } from './useBranchSettings'
import ParameterFields from './ParameterFields.vue'
import FavoriteFields from './FavoriteFields.vue'
import ResourceActions from './ResourceActions.vue'
import StrategyPicker from './StrategyPicker.vue'
import VramPicker from './VramPicker.vue'
import './simpleConfig.css'

const emit = defineEmits<{ close: []; full: [] }>()
const { sections, available, attachSetting, target } = useBranchSettings((node) => !!groupFor(node))
const icons = {
  model: Box,
  data: Images,
  method: Workflow,
  train: SlidersHorizontal,
  runtime: Cpu,
  output: FolderOutput,
}
const scroll = ref<HTMLElement>()
const index = ref<HTMLElement>()
const active = ref<SimpleStep>()
const showFavorites = ref(false)
let directed = false
function resumeTracking() {
  directed = false
}
function trackSection() {
  if (!scroll.value || directed || showFavorites.value) return
  active.value = groups.value[visibleSectionIndex(scroll.value, '.simple-group')]?.id
}
watch(
  active,
  () => {
    index.value
      ?.querySelector('[aria-current="step"]')
      ?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  },
  { flush: 'post' },
)
const groupLimit = 6
const unrolled = ref(new Set<SimpleStep>())
const isTraining = computed(() => runTarget.value?.kind === 'train')
const groups = computed(() => {
  if (!isTraining.value) return []
  const rows = sections.value.flatMap((entry) => {
    const group = groupFor(entry.node)
    if (!group) return []
    const fields = entry.rows.filter((row) => basicField(group, entry.node, row))
    if (!fields.length && !['runtime', 'model', 'dataset', 'subset'].includes(entry.node.kind)) return []
    return [{ ...entry, group, fields }]
  })
  return steps.flatMap((step) => {
    const members = rows.filter((entry) => entry.group === step.id)
    const add = step.id === 'runtime' ? 'runtime' : step.id === 'train' ? 'optimizer' : undefined
    const extra = add && available.value.includes(add) ? add : undefined
    if (!members.length && !extra) return []
    const visible = unrolled.value.has(step.id) ? members : members.slice(0, groupLimit)
    const pending = members.reduce((total, n) => total + n.warnings.length, 0)
    return [{ ...step, members, visible, extra, pending, remaining: members.length - visible.length }]
  })
})
const title = computed(() => runTarget.value?.label || doc.value.name || tx('当前训练任务'))
const page = activePage.value
watch(target, () => {
  unrolled.value.clear()
  resumeTracking()
  active.value = undefined
  if (scroll.value) scroll.value.scrollTop = 0
})
watch(
  groups,
  (next) => {
    if (!next.some((g) => g.id === active.value)) active.value = next[0]?.id
  },
  { immediate: true, flush: 'post' },
)
async function locate(group: SimpleStep) {
  directed = true
  showFavorites.value = false
  active.value = group
  await nextTick()
  const el = scroll.value?.querySelector<HTMLElement>('[data-step="' + group + '"]')
  el?.scrollIntoView({ block: 'start', behavior: motion.value ? 'smooth' : 'instant' })
  el?.focus({ preventScroll: true })
}
async function attach(kind: string, group: SimpleStep) {
  if (!attachSetting(kind)) return
  unrolled.value.add(group)
  await nextTick()
  locate(group)
}
async function full(id = '', key = '') {
  emit('full')
  if (!id) return
  await nextTick()
  if (activePage.value === page) jump(id, key, true)
}
// A check may refer to a bound value, a fully expanded field or a different
// module. Show the real owner in the full editor when the short form lacks it.
watch(focus, async ({ id, field }) => {
  if (!id) return
  showFavorites.value = false
  const group = groups.value.find((g) => g.members.some((entry) => entry.node.id === id))
  if (!group) return full(id, field)
  directed = true
  active.value = group.id
  unrolled.value.add(group.id)
  await nextTick()
  const item = [...(scroll.value?.querySelectorAll<HTMLElement>('[data-owner]') ?? [])].find(
    (el) => el.dataset.owner === id,
  )
  if (!item) return
  const control = field
    ? [...item.querySelectorAll<HTMLElement>('[data-parameter]')].find(
        (el) => el.dataset.parameter === field,
      )
    : item
  if (!control) return full(id, field)
  control.scrollIntoView({ block: 'center', behavior: 'instant' })
  if (field)
    focusField(
      control.querySelector('.control :is(input,textarea,select,button):not(:disabled)'),
      id,
      field,
    )
})
</script>
<template>
  <section class="simple-config" :aria-label="tx('简洁配置')">
    <header class="simple-top">
      <h2>
        <ListFilter :size="18" />
        {{ tx('简洁配置') }}
      </h2>
      <span class="simple-title" :title="title">{{ title }}</span>
      <button class="outline" @click="full()">
        <SlidersHorizontal :size="15" />
        {{ tx('训练面板') }}
      </button>
      <button class="outline" @click="emit('close')">
        <ArrowLeft :size="15" />
        {{ tx('返回画布') }}
      </button>
    </header>
    <template v-if="isTraining && groups.length">
      <div class="simple-layout">
        <nav ref="index" :aria-label="tx('配置步骤')" class="simple-index">
          <button :aria-current="showFavorites ? 'step' : undefined" @click="showFavorites = true">
            <Star :size="16" />
            {{ tx('常用参数') }}
          </button>
          <button
            v-for="group in groups"
            :key="group.id"
            :aria-current="!showFavorites && active === group.id ? 'step' : undefined"
            :aria-label="group.title"
            @click="locate(group.id)"
          >
            <component :is="icons[group.id]" :size="16" />
            {{ group.title }}
            <span v-if="group.pending" class="simple-count" :title="tx('有 {0} 项待核对', group.pending)">
              {{ group.pending }}
            </span>
          </button>
          <button v-if="!readonly" class="simple-review" @click="prepareOpen = true">
            <span>{{ attention.length ? tx('待核对 {0} 项', attention.length) : tx('核对训练设置') }}</span>
            <ChevronRight :size="15" />
          </button>
        </nav>
        <div
          ref="scroll"
          class="simple-scroll"
          @scroll.passive="trackSection"
          @wheel.passive="resumeTracking"
          @touchstart.passive="resumeTracking"
          @pointerdown="resumeTracking"
          @keydown="resumeTracking"
        >
          <FavoriteFields v-if="showFavorites" class="simple-sheet" prefix="fav-simple-" />
          <div v-else class="simple-sheet">
            <section
              v-for="group in groups"
              :key="group.id"
              :data-step="group.id"
              :aria-label="group.title"
              class="simple-group"
              tabindex="-1"
            >
              <header>
                <h3>
                  <component :is="icons[group.id]" :size="18" />
                  {{ group.title }}
                </h3>
                <ResourceActions v-if="group.members.length === 1" :node="group.members[0].node" />
                <button v-if="group.extra" class="outline" @click="attach(group.extra, group.id)">
                  <Plus :size="14" />
                  {{ group.extra === 'runtime' ? tx('添加训练加速') : tx('添加优化器') }}
                </button>
                <button
                  v-if="group.members.length"
                  class="simple-detail"
                  :aria-label="tx('查看{0}详细设置', group.title)"
                  @click="full(group.members[0].node.id)"
                >
                  {{ tx('详细设置') }}
                  <ChevronRight :size="14" />
                </button>
              </header>
              <div
                v-for="entry in group.visible"
                :key="entry.node.id"
                :data-owner="entry.node.id"
                class="simple-owner"
              >
                <div v-if="entry.shared > 1 || group.members.length > 1" class="simple-owner-head">
                  <strong v-if="group.members.length > 1">
                    {{
                      entry.name === group.title && entry.node.kind === 'subset'
                        ? tx('图文来源')
                        : entry.name
                    }}
                  </strong>
                  <span v-if="entry.shared > 1" class="shared-note">
                    <Share2 :size="14" />
                    {{ tx('影响 {0} 个目标', entry.shared) }}
                  </span>
                  <ResourceActions v-if="group.members.length > 1" :node="entry.node" />
                </div>
                <div v-if="entry.node.kind === 'runtime'" class="simple-placement">
                  <StrategyPicker :node="entry.node" />
                  <VramPicker
                    v-if="snapshot.capabilities.features.includes('vram_budget')"
                    :node="entry.node"
                  />
                </div>
                <div v-if="entry.fields.length" class="parameter-grid">
                  <ParameterFields
                    :current="entry.node"
                    :fields="entry.fields"
                    :prefix="'simple-' + entry.node.id + '-'"
                  />
                </div>
                <div v-for="(issue, i) in entry.warnings" :key="i" class="simple-warning">
                  <span>{{ issue.message }}</span>
                  <button v-if="issue.field" @click="focusSetting(entry.node.id, issue.field)">
                    {{ tx('定位参数') }}
                  </button>
                  <button v-else @click="emit('close')">{{ tx('查看连线') }}</button>
                </div>
              </div>
              <button v-if="group.remaining" class="outline" @click="unrolled.add(group.id)">
                {{ tx('展开其余 {0} 项', group.remaining) }}
              </button>
            </section>
            <p class="simple-foot">
              {{ tx('仅显示当前任务的基础设置。其他参数和连线沿用工作流，可在训练面板中查看。') }}
            </p>
          </div>
        </div>
      </div>
    </template>
    <div v-else class="simple-empty">
      <Workflow :size="32" />
      <h3>{{ targets.length ? tx('请先选择训练目标') : tx('当前工作流没有训练任务') }}</h3>
      <p>
        {{
          targets.length ? tx('在顶部选择要配置的训练任务。') : tx('从模板开始，或返回画布连接训练任务。')
        }}
      </p>
      <button v-if="!readonly && !targets.length" class="primary" @click="startOpen = 'templates'">
        {{ tx('选择工作流模板') }}
      </button>
      <button v-else-if="!readonly" class="outline" @click="prepareOpen = true">
        {{ tx('选择训练目标') }}
      </button>
    </div>
  </section>
</template>
