<script setup lang="ts">
import KeyHint from './KeyHint.vue'
import PaneDivider from './PaneDivider.vue'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { startOpen, type WorkflowSource } from './setup'
import { FilePlus2, FolderOpen, PanelLeftClose, PanelLeftOpen, LibraryBig, ArrowUpRight } from '@lucide/vue'
import { navFolded, setNavFolded } from '../theme'
import { manage, opened, pageBusy, resourcePage, showLibrary } from '../library/state'
import { readonly } from '../flow/editor'
import { panel, activeCount } from '../run/state'

const props = defineProps<{ tool?: 'settings' | 'sampling' }>()
const emit = defineEmits<{ settings: []; canvas: []; sampling: []; navigate: [] }>()
const screen = matchMedia('(max-width: 1100px)')
const narrow = ref(screen.matches),
  overlay = ref(false)
function resize() {
  narrow.value = screen.matches
  overlay.value = false
}
screen.addEventListener('change', resize)
onBeforeUnmount(() => screen.removeEventListener('change', resize))
const folded = computed(() => (narrow.value ? !overlay.value : navFolded.value))
function escape(e: KeyboardEvent) {
  if (!overlay.value) return
  e.stopPropagation()
  overlay.value = false
}
function beginWorkflow(source: WorkflowSource) {
  overlay.value = false
  startOpen.value = source
}
function preferences() {
  overlay.value = false
  emit('settings')
}
function toggle() {
  if (narrow.value) overlay.value = !overlay.value
  else setNavFolded(!navFolded.value)
}

const pages = [
  {
    id: 'canvas',
    name: '训练画布',
    path: 'M2 2H10V8H2ZM14 12H22V20H14ZM10 4H17V6H10ZM16 6H18V12H16ZM5 8H7V16H14V18H5Z',
  },
  {
    id: 'queue',
    name: '训练队列',
    path: 'M2 3H5V6H2ZM8 3H22V6H8ZM2 10H5V13H2ZM8 10H17V13H8ZM2 17H5V20H2ZM8 17H14V20H8ZM18 15H20V17H22V19H20V21H18Z',
  },
  {
    id: 'sampling',
    name: '生图采样',
    path: 'M2 4H13V6H4V19H20V12H22V21H2ZM6 17V15H8V13H10V11H12V13H14V15H16V13H18V17ZM6 8H9V11H6ZM17 1H19V4H22V6H19V9H17V6H14V4H17Z',
  },
  {
    id: 'model',
    name: '模型管理',
    path: 'M9 2H15V4H19V6H22V18H19V20H15V22H9V20H5V18H2V6H5V4H9ZM9 5V7H6V8H10V10H14V8H18V7H15V5ZM5 10V16H8V18H11V12H8V10ZM13 12V18H16V16H19V10H16V12Z',
  },
  {
    id: 'dataset',
    name: '数据集管理',
    path: 'M2 3H22V19H2ZM5 6V15H7V12H9V10H12V12H14V14H16V12H19V6ZM15 7H18V10H15ZM5 20H19V22H5Z',
  },
  {
    id: 'workflow',
    name: '工作流管理',
    path: 'M2 2H11V10H2ZM5 5V7H8V5ZM14 14H22V22H14ZM17 17V19H19V17ZM5 10H8V16H14V19H5ZM12 5H19V12H16V8H12Z',
  },
] as const
const active = computed(() => props.tool ?? resourcePage.value ?? (panel.value ? 'queue' : 'canvas'))
const offset = computed(() => pages.findIndex((p) => p.id === active.value))
const resourcesStart = pages.findIndex((p) => p.id === 'model')
function go(id: (typeof pages)[number]['id']) {
  overlay.value = false
  if (id === 'sampling') return emit('sampling')
  emit('navigate')
  if (id === 'canvas' || id === 'queue') {
    opened.value = undefined
    panel.value = id === 'queue'
    if (id === 'canvas') emit('canvas')
  } else manage(id)
}
watch(opened, () => {
  overlay.value = false
})
</script>
<template>
  <div class="nav-anchor" :class="{ folded, overlay, narrow }">
    <button v-if="overlay" aria-label="关闭导航" class="nav-shade" @click="overlay = false" />
    <aside aria-label="工作区侧栏" class="nav-rail" @keydown.esc="escape">
      <div class="brand" title="LP-LatentPilot">
        <img src="/mark.svg" width="30" height="30" alt="" />
        <strong>LP-LatentPilot</strong>
      </div>
      <button
        class="rail-toggle"
        :aria-expanded="!folded"
        aria-controls="workspace-navigation"
        :title="folded ? '展开侧边栏' : '折叠侧边栏'"
        :aria-label="folded ? '展开侧边栏' : '折叠侧边栏'"
        @click="toggle"
      >
        <component :is="folded ? PanelLeftOpen : PanelLeftClose" :size="17" />
        <span>工作区</span>
        <i aria-hidden="true" />
      </button>
      <button
        class="rail-new"
        title="新建工作流"
        aria-label="新建工作流"
        aria-haspopup="dialog"
        :disabled="readonly || pageBusy"
        @click="beginWorkflow('templates')"
      >
        <FilePlus2 :size="18" />
        <span>新建工作流</span>
      </button>
      <button
        class="rail-open"
        title="打开本地工作流 (Ctrl + O)"
        aria-label="打开本地工作流"
        aria-keyshortcuts="Control+o Meta+o"
        aria-haspopup="dialog"
        :disabled="readonly || pageBusy"
        @click="beginWorkflow('local')"
      >
        <FolderOpen :size="18" />
        <span>打开工作流</span>
      </button>
      <nav
        id="workspace-navigation"
        aria-label="工作区导航"
        :style="{ '--row': offset, '--section': offset >= resourcesStart ? 1 : 0 }"
      >
        <i v-if="offset >= 0" class="rail-highlight" aria-hidden="true" />
        <template v-for="page in pages" :key="page.id">
          <button
            v-if="page.id === 'model'"
            class="shelf-trigger"
            :disabled="readonly || pageBusy"
            title="打开资源库浮窗"
            aria-label="资源库"
            aria-haspopup="dialog"
            @click="showLibrary(resourcePage ?? 'model')"
          >
            <span>资源库</span>
            <component :is="folded ? LibraryBig : ArrowUpRight" :size="folded ? 17 : 15" />
          </button>
          <button
            class="rail-link"
            :disabled="pageBusy || (readonly && !['canvas', 'queue', 'sampling'].includes(page.id))"
            :title="page.id === 'sampling' ? '生图采样 · 单图采样与权重对比' : page.name"
            :aria-label="page.name"
            :aria-current="active === page.id ? 'page' : undefined"
            @click="go(page.id)"
          >
            <svg class="pixel" viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
              <path fill-rule="evenodd" :d="page.path" />
            </svg>
            <span>{{ page.name }}</span>
            <b v-if="page.id === 'queue' && activeCount">{{ activeCount }}</b>
          </button>
        </template>
      </nav>
      <div class="nav-tail">
        <button
          class="settings-trigger rail-link"
          aria-label="设置"
          title="设置 (Ctrl + ,)"
          :aria-current="tool === 'settings' ? 'page' : undefined"
          :disabled="pageBusy"
          aria-keyshortcuts="Control+, Meta+,"
          @click="preferences"
        >
          <svg class="pixel" viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
            <path
              fill-rule="evenodd"
              d="M9 2H15V5H19V8H22V16H19V19H15V22H9V19H5V16H2V8H5V5H9ZM8 8V16H16V8ZM10 10H14V14H10Z"
            />
          </svg>
          <span>设置</span>
          <KeyHint keys="Ctrl + ," />
        </button>
      </div>
    </aside>
    <PaneDivider v-if="!folded" pane="menu" />
  </div>
</template>
