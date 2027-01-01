<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import KeyHint from './KeyHint.vue'
import PaneDivider from './PaneDivider.vue'
import { moveMenuFocus } from './menuNavigation'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { startOpen, type WorkflowSource } from './setup'
import {
  FilePlus2,
  FolderOpen,
  PanelLeftClose,
  PanelLeftOpen,
  LibraryBig,
  ArrowUpRight,
  Workflow,
  ListFilter,
  ListVideo,
  Image,
  Box,
  Images,
  Folders,
  BookMarked,
  Settings,
} from '@lucide/vue'
import PixelGlyph from './PixelGlyph.vue'
import { classic, navFolded, setNavFolded } from '../theme'
import { manage, opened, pageBusy, resourcePage, showLibrary } from '../library/state'
import { editorView, readonly } from '../flow/editor'
import { panel, activeCount } from '../run/state'

const props = defineProps<{ tool?: 'settings' | 'sampling' | 'prompts' }>()
const emit = defineEmits<{
  settings: []
  canvas: []
  simple: []
  sampling: []
  prompts: []
  navigate: []
}>()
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
function navigate(e: KeyboardEvent) {
  const rail = e.currentTarget as HTMLElement
  if (e.key !== 'Escape') return moveMenuFocus(e, rail)
  if (e.defaultPrevented || e.isComposing || !overlay.value) return
  e.preventDefault()
  e.stopPropagation()
  overlay.value = false
  rail.querySelector<HTMLElement>('.rail-toggle')?.focus()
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
    get name() {
      return tx('训练画布')
    },
    icon: Workflow,
  },
  {
    id: 'simple',
    get name() {
      return tx('简洁配置')
    },
    icon: ListFilter,
  },
  {
    id: 'queue',
    get name() {
      return tx('训练队列')
    },
    icon: ListVideo,
  },
  {
    id: 'sampling',
    get name() {
      return tx('生图采样')
    },
    icon: Image,
  },
  {
    id: 'model',
    get name() {
      return tx('模型管理')
    },
    icon: Box,
  },
  {
    id: 'dataset',
    get name() {
      return tx('数据集管理')
    },
    icon: Images,
  },
  {
    id: 'workflow',
    get name() {
      return tx('工作流管理')
    },
    icon: Folders,
  },
  {
    id: 'prompts',
    get name() {
      return tx('提示词管理')
    },
    icon: BookMarked,
  },
] as const
const active = computed(
  () =>
    props.tool ??
    resourcePage.value ??
    (panel.value ? 'queue' : editorView.value === 'simple' ? 'simple' : 'canvas'),
)
function go(id: (typeof pages)[number]['id']) {
  overlay.value = false
  if (id === 'sampling') return emit('sampling')
  if (id === 'prompts') return emit('prompts')
  emit('navigate')
  if (id === 'canvas' || id === 'simple' || id === 'queue') {
    opened.value = undefined
    panel.value = id === 'queue'
    if (id === 'canvas') emit('canvas')
    if (id === 'simple') emit('simple')
  } else manage(id)
}
watch(opened, () => {
  overlay.value = false
})
</script>
<template>
  <div class="nav-anchor" :class="{ folded, overlay, narrow }">
    <button v-if="overlay" :aria-label="tx('关闭导航')" class="nav-shade" @click="overlay = false" />
    <aside :aria-label="tx('工作区侧栏')" class="nav-rail" @keydown="navigate">
      <div class="brand" title="LP-LatentPilot">
        <img src="/mark.svg" width="30" height="30" alt="" />
        <strong>LP-LatentPilot</strong>
      </div>
      <button
        class="rail-toggle"
        :aria-expanded="!folded"
        aria-controls="workspace-navigation"
        :title="folded ? tx('展开侧边栏') : tx('折叠侧边栏')"
        :aria-label="folded ? tx('展开侧边栏') : tx('折叠侧边栏')"
        @click="toggle"
      >
        <component :is="folded ? PanelLeftOpen : PanelLeftClose" :size="17" />
        <span>{{ tx('工作区') }}</span>
        <i v-if="classic" aria-hidden="true" />
      </button>
      <button
        class="rail-new"
        :title="tx('新建工作流')"
        :aria-label="tx('新建工作流')"
        aria-haspopup="dialog"
        :disabled="readonly || pageBusy"
        @click="beginWorkflow('templates')"
      >
        <FilePlus2 :size="18" />
        <span>{{ tx('新建工作流') }}</span>
      </button>
      <button
        class="rail-open"
        :title="tx('打开本地工作流 (Ctrl + O)')"
        :aria-label="tx('打开本地工作流')"
        aria-keyshortcuts="Control+o Meta+o"
        aria-haspopup="dialog"
        :disabled="readonly || pageBusy"
        @click="beginWorkflow('local')"
      >
        <FolderOpen :size="18" />
        <span>{{ tx('打开工作流') }}</span>
      </button>
      <nav id="workspace-navigation" :aria-label="tx('工作区导航')">
        <template v-for="page in pages" :key="page.id">
          <button
            v-if="page.id === 'model'"
            class="shelf-trigger"
            :disabled="readonly || pageBusy"
            :title="tx('打开资源库浮窗')"
            :aria-label="tx('资源库')"
            aria-haspopup="dialog"
            @click="showLibrary(resourcePage ?? 'model')"
          >
            <span>{{ tx('资源库') }}</span>
            <component :is="folded ? LibraryBig : ArrowUpRight" :size="folded ? 17 : 15" />
          </button>
          <button
            class="rail-link"
            :disabled="
              pageBusy || (readonly && !['canvas', 'simple', 'queue', 'sampling'].includes(page.id))
            "
            :title="page.id === 'sampling' ? tx('生图采样 · 单图采样与权重对比') : page.name"
            :aria-label="page.name"
            :aria-current="active === page.id ? 'page' : undefined"
            @click="go(page.id)"
          >
            <i v-if="active === page.id" class="rail-highlight" aria-hidden="true" />
            <PixelGlyph v-if="classic" :name="page.id" :size="20" />
            <component v-else :is="page.icon" :size="18" aria-hidden="true" />
            <span>{{ page.name }}</span>
            <b v-if="page.id === 'queue' && activeCount">{{ activeCount }}</b>
          </button>
        </template>
      </nav>
      <div class="nav-tail">
        <button
          class="settings-trigger rail-link"
          :aria-label="tx('设置')"
          :title="tx('设置 (Ctrl + ,)')"
          :aria-current="tool === 'settings' ? 'page' : undefined"
          :disabled="pageBusy"
          aria-keyshortcuts="Control+, Meta+,"
          @click="preferences"
        >
          <PixelGlyph v-if="classic" name="settings" :size="20" />
          <Settings v-else :size="18" aria-hidden="true" />
          <span>{{ tx('设置') }}</span>
          <KeyHint keys="Ctrl + ," />
        </button>
      </div>
    </aside>
    <PaneDivider v-if="!folded" pane="menu" />
  </div>
</template>
