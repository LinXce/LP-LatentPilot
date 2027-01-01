<script setup lang="ts">
import KeyHint from './KeyHint.vue'
import { ref, computed, onMounted, onScopeDispose } from 'vue'
import {
  Minimize2,
  Plus,
  Search,
  LibraryBig,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  ChevronDown,
  SlidersHorizontal,
  ClipboardCheck,
  X,
  ArrowLeft,
  Share2,
  ListFilter,
} from '@lucide/vue'
import { readonly, doc } from '../flow/editor'
import { icons, color } from '../flow/visual'
import { showLibrary } from '../library/state'
import { online, specs } from '../client'
import { preflight } from '../flow/preflight'
import { modes, useTrainingPanel } from './useTrainingPanel'
import ParameterFields from './ParameterFields.vue'
import AccelerationPanel from './AccelerationPanel.vue'
import { focusSetting, runTarget } from './setup'
import './trainingPanel.css'

const emit = defineEmits<{ close: [] }>()
const {
  search,
  mode,
  includeOthers,
  hasOthers,
  available,
  attach,
  active,
  page,
  filtered,
  pageCount,
  display,
  count,
  toggle,
  scroll,
  resumeTracking,
  locate,
  initial,
} = useTrainingPanel()
const input = ref<HTMLInputElement>()
const root = ref<HTMLElement>()
const title = computed(
  () =>
    runTarget.value?.label || (runTarget.value ? specs.value[runTarget.value.kind]?.title : '当前工作流'),
)
function clear() {
  search.value = ''
  input.value?.focus()
}
function keydown(event: KeyboardEvent) {
  if (
    event.isComposing ||
    event.defaultPrevented ||
    !root.value ||
    root.value.closest('[inert]') ||
    document.querySelector('dialog[open]')
  )
    return
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'f') {
    event.preventDefault()
    input.value?.focus()
    input.value?.select()
  }
}
function chooseMode(id: typeof mode.value) {
  search.value = ''
  mode.value = id
}
onMounted(() => {
  window.addEventListener('keydown', keydown, true)
  void initial()
})
onScopeDispose(() => window.removeEventListener('keydown', keydown, true))
</script>
<template>
  <section class="training-panel" aria-label="训练面板" ref="root">
    <header class="settings-toolbar">
      <h2>
        <SlidersHorizontal :size="17" aria-hidden="true" />
        训练面板
      </h2>
      <div class="form-search search-field">
        <Search :size="16" aria-hidden="true" />
        <input
          type="search"
          placeholder="搜索节点、参数或原生字段"
          v-model="search"
          ref="input"
          aria-label="搜索训练参数"
          aria-keyshortcuts="Control+f Meta+f"
          @keydown.esc="!$event.isComposing && search && ($event.preventDefault(), clear())"
        />
        <button v-if="search" aria-label="清空参数搜索" @click="clear"><X :size="14" /></button>
        <KeyHint v-else keys="Ctrl + F" />
      </div>
      <div class="form-modes" role="group" aria-label="显示参数">
        <button
          v-for="item in modes"
          :key="item.id"
          :aria-pressed="(search.trim() ? 'all' : mode) === item.id"
          :title="item.id === 'changed' ? '仅显示模板、导入或手动填写的显式设置' : undefined"
          @click="chooseMode(item.id)"
        >
          {{ item.name }}
        </button>
      </div>
      <span class="form-total" role="status">{{ count }} 项</span>
      <button
        class="back-to-canvas outline"
        aria-label="返回画布"
        title="收起训练面板，返回画布"
        @click="emit('close')"
      >
        <Minimize2 :size="15" />
        返回画布
      </button>
    </header>
    <div class="parameter-workspace">
      <nav class="parameter-nav" ref="directory" aria-label="参数分组">
        <div class="form-scope">
          <select v-if="hasOthers" aria-label="参数范围" v-model="includeOthers">
            <option :value="false">当前分支</option>
            <option :value="true">全部节点</option>
          </select>
          <strong v-else :title="title">{{ title }}</strong>
          <select
            v-if="filtered.length"
            class="jump-section"
            aria-label="跳转参数分组"
            :value="active"
            @change="locate(($event.target as HTMLSelectElement).value)"
          >
            <option v-for="entry in filtered" :key="entry.node.id" :value="entry.node.id">
              {{ entry.name }}
            </option>
          </select>
        </div>
        <div class="section-links">
          <template v-for="(entry, i) in filtered" :key="entry.node.id">
            <h3 v-if="i === 0 || entry.section !== filtered[i - 1].section">{{ entry.section }}</h3>
            <button
              :aria-current="active === entry.node.id"
              :aria-label="entry.name"
              :aria-description="entry.warnings[0]?.message"
              :title="entry.name"
              @click="locate(entry.node.id)"
            >
              <component
                :is="icons[entry.node.kind] || icons.unknown"
                :size="16"
                :style="{ color: color(entry.node.kind) }"
              />
              <span>{{ entry.name }}</span>
              <b v-if="entry.warnings.length" class="count" :title="entry.warnings[0].message">
                {{ entry.warnings.length }}
              </b>
              <ChevronRight v-else-if="active === entry.node.id" :size="14" />
            </button>
          </template>
        </div>
        <div class="optional-settings" v-if="available.length">
          <h3>可选配置</h3>
          <button
            v-for="kind in available"
            :key="kind"
            :aria-label="'添加' + specs[kind].title"
            :title="'新建「' + specs[kind].title + '」并连接到当前训练任务'"
            @click="attach(kind)"
          >
            <Plus :size="15" />
            {{ specs[kind].title }}
          </button>
        </div>
      </nav>
      <div class="parameter-body">
        <div
          class="parameter-scroll"
          ref="panel"
          @scroll.passive="scroll"
          @wheel.passive="resumeTracking"
          @touchstart.passive="resumeTracking"
          @pointerdown="resumeTracking"
          @keydown="resumeTracking"
          tabindex="-1"
        >
          <div class="parameter-page">
            <section
              v-for="entry in display"
              :key="entry.node.id"
              class="training-section"
              :data-section="entry.node.id"
              @focusin="active = entry.node.id"
              :aria-label="entry.name"
            >
              <header class="parameter-heading">
                <component
                  :is="icons[entry.node.kind] || icons.unknown"
                  :size="19"
                  :style="{ color: color(entry.node.kind) }"
                />
                <h3>{{ entry.name }}</h3>
                <span v-if="entry.inactive" class="inactive-note">不参与当前分支</span>
                <span
                  v-if="entry.shared > 1"
                  class="shared-note"
                  title="此节点由多个目标共用，修改会影响这些目标"
                >
                  <Share2 :size="13" />
                  影响 {{ entry.shared }} 个目标
                </span>
                <div class="grow" />
                <button
                  v-if="!readonly && ['model', 'dataset', 'subset'].includes(entry.node.kind)"
                  class="form-library"
                  @click="showLibrary(entry.node.kind === 'model' ? 'model' : 'dataset', entry.node.id)"
                >
                  <LibraryBig :size="14" />
                  {{
                    entry.node.kind === 'model'
                      ? '从模型库选用'
                      : entry.node.kind === 'dataset'
                        ? '从数据集库添加'
                        : '从数据集库选用'
                  }}
                </button>
                <button
                  v-if="!readonly && ['model', 'dataset'].includes(entry.node.kind)"
                  class="form-verify"
                  :disabled="!online"
                  @click="preflight(entry.node.kind as 'model' | 'dataset', entry.node.id)"
                >
                  <ClipboardCheck :size="14" />
                  {{ entry.node.kind === 'model' ? '检查模型' : '检查数据集' }}
                </button>
                <button
                  v-if="!search.trim() && mode === 'common' && entry.extra"
                  class="form-more"
                  :aria-expanded="entry.showAll"
                  :aria-label="(entry.showAll ? '收起' : '展开') + entry.name + '的更多参数'"
                  @click="toggle(entry.node.id)"
                >
                  {{ entry.showAll ? '收起' : '展开' }}详细设置 · {{ entry.extra }} 项
                  <small v-if="entry.extraChanged">已改 {{ entry.extraChanged }}</small>
                  <component :is="entry.showAll ? ChevronUp : ChevronDown" :size="14" />
                </button>
              </header>
              <AccelerationPanel v-if="entry.node.kind === 'runtime'" :node="entry.node" />
              <p v-for="(issue, i) in entry.warnings" :key="i" class="form-warning">
                {{ issue.message }}
                <button
                  v-if="issue.field && entry.rows.some((row) => row.key === issue.field)"
                  @click="focusSetting(entry.node.id, issue.field)"
                >
                  定位参数
                  <ChevronRight :size="13" />
                </button>
              </p>
              <div class="parameter-grid" :class="{ trio: entry.visible.length === 3 }">
                <ParameterFields
                  :current="entry.node"
                  :fields="entry.visible"
                  :prefix="'section-' + entry.node.id + '-'"
                />
              </div>
              <button v-if="!entry.visible.length" class="outline" @click="toggle(entry.node.id)">
                查看本组参数
              </button>
            </section>
            <div v-if="!display.length" class="form-empty">
              <ListFilter :size="28" />
              <strong>
                {{
                  search.trim()
                    ? '没有匹配的参数'
                    : mode === 'changed'
                      ? '没有已修改的参数'
                      : '当前范围没有可编辑的参数'
                }}
              </strong>
              <button v-if="search.trim() || mode === 'changed'" class="outline" @click="chooseMode('all')">
                查看全部参数
              </button>
              <button v-else-if="hasOthers && !includeOthers" class="outline" @click="includeOthers = true">
                显示全部节点
              </button>
              <button v-else class="outline" @click="emit('close')">
                <ArrowLeft :size="15" />
                {{ doc.nodes.length ? '返回画布' : '返回画布添加节点' }}
              </button>
            </div>
          </div>
        </div>
        <div v-if="pageCount > 1" class="parameter-pager">
          <button aria-label="上一页参数" :disabled="page === 0" @click="page--">
            <ChevronLeft :size="14" />
          </button>
          <span>第 {{ page + 1 }} / {{ pageCount }} 页</span>
          <button aria-label="下一页参数" :disabled="page >= pageCount - 1" @click="page++">
            <ChevronRight :size="14" />
          </button>
        </div>
      </div>
    </div>
  </section>
</template>
