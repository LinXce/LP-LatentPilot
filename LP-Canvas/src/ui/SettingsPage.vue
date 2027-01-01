<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import KeyHint from './KeyHint.vue'
import { computed, defineAsyncComponent, ref } from 'vue'
import { Database, HardDrive, Keyboard, Palette, RefreshCw } from '@lucide/vue'
import { online, snapshot } from '../client'
import AppearanceSettings from './AppearanceSettings.vue'
import ServiceSettings from './ServiceSettings.vue'
import MenuTabs from './MenuTabs.vue'

const version = __CANVAS_VERSION__
const StorageSettings = defineAsyncComponent(() => import('./StorageSettings.vue'))
const UpdateSettings = defineAsyncComponent(() => import('./UpdateSettings.vue'))
const pages = [
  {
    id: 'appearance',
    get label() {
      return tx('外观')
    },
    icon: Palette,
  },
  {
    id: 'service',
    get label() {
      return tx('资源与服务')
    },
    icon: HardDrive,
  },
  {
    id: 'storage',
    get label() {
      return tx('存储空间')
    },
    icon: Database,
  },
  {
    id: 'updates',
    get label() {
      return tx('软件更新')
    },
    icon: RefreshCw,
  },
  {
    id: 'shortcuts',
    get label() {
      return tx('快捷键')
    },
    icon: Keyboard,
  },
] as const
const props = defineProps<{ initial: 'appearance' | 'service' }>()
const emit = defineEmits<{ close: [] }>()
const page = ref<(typeof pages)[number]['id']>(props.initial)
const confirming = ref(false)
const shortcuts = computed(() => [
  [tx('打开本地工作流'), 'Ctrl + O'],
  [tx('保存工作流'), 'Ctrl + S'],
  [tx('另存为工作流'), 'Ctrl + Shift + S'],
  [tx('重命名选中的页签'), 'F2'],
  [tx('打开工作流页签菜单'), 'Shift + F10'],
  [tx('打开设置'), 'Ctrl + ,'],
  [tx('适应视图'), 'F'],
  [tx('添加节点'), tx('空格')],
  [tx('撤销'), 'Ctrl + Z'],
  [tx('重做'), 'Ctrl + Y'],
  [tx('复制'), 'Ctrl + C'],
  [tx('粘贴'), 'Ctrl + V'],
  [tx('创建副本'), 'Ctrl + D'],
  [tx('全选节点'), 'Ctrl + A'],
  [tx('组成分组'), 'Ctrl + G'],
  [tx('取消分组'), 'Ctrl + Shift + G'],
  [tx('删除所选节点或连线'), 'Delete'],
  [tx('取消当前操作'), 'Esc'],
])
</script>
<template>
  <section class="workspace-page settings-page" :aria-label="tx('设置')">
    <div class="settings-content">
      <h2 v-if="confirming">{{ tx('退出本机训练服务') }}</h2>
      <MenuTabs v-if="!confirming" id="settings" v-model="page" :label="tx('设置页面')" :items="pages" />
      <div
        :key="page"
        class="settings-panel"
        :tabindex="page === 'shortcuts' ? 0 : undefined"
        id="settings-panel"
        :role="confirming ? undefined : 'tabpanel'"
        :aria-labelledby="confirming ? undefined : 'settings-' + page"
      >
        <AppearanceSettings v-if="page === 'appearance'" />
        <StorageSettings v-else-if="page === 'storage'" />
        <UpdateSettings v-else-if="page === 'updates'" />
        <ServiceSettings
          v-else-if="page === 'service'"
          @close="emit('close')"
          @confirm="confirming = $event"
        />
        <template v-else>
          <dl class="shortcuts">
            <div v-for="[action, keys] in shortcuts" :key="keys">
              <dt>{{ action }}</dt>
              <dd>
                <KeyHint :keys="keys" />
              </dd>
            </div>
          </dl>
          <p>{{ tx('在画布上使用这些快捷键。编辑输入框时保留文本快捷键。') }}</p>
        </template>
      </div>
      <div v-if="!confirming && page !== 'updates'" class="versions">
        <span>LP-Canvas {{ version }}</span>
        <span v-if="online">LP-Trainer {{ snapshot.capabilities.engine_version }}</span>
      </div>
    </div>
  </section>
</template>
<style scoped>
.settings-content {
  display: flex;
  flex-direction: column;
  max-width: 960px;
  min-height: 0;
  height: 100%;
  width: 100%;
  align-self: center;
  padding: var(--gutter-page) var(--gutter-page) 0;
}
.settings-content h2 {
  font-size: 16px;
  margin: 0;
}
.menu-tabs {
  flex: none;
}
.menu-tabs :deep(button) {
  min-height: 44px;
  font-size: 14px;
  padding-inline: 16px;
}
.settings-panel {
  flex: 1;
  padding: 24px 4px;
  overflow: auto;
  overscroll-behavior: contain;
  outline-offset: -3px;
}
.versions {
  border-top: 1px solid var(--line);
  padding-block: 16px;
  display: flex;
  flex-wrap: wrap;
  gap: 4px 16px;
  color: var(--muted);
  font-size: 12px;
}
.shortcuts {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  column-gap: 24px;
  margin: 0;
}
.shortcuts div {
  display: flex;
  align-items: center;
  gap: 6px;
  justify-content: space-between;
  border-bottom: 1px solid var(--line);
  padding: 12px 0;
  font-size: 13px;
}
.shortcuts dd {
  margin: 0;
  color: var(--a);
}
@container (max-width: 680px) {
  .settings-content {
    padding: 8px 10px 0;
  }
  .menu-tabs :deep(button svg) {
    display: none;
  }
  .menu-tabs :deep(button) {
    flex: 1;
    padding-inline: 2px;
    font-size: 12px;
  }
  .settings-panel {
    padding: 14px 4px;
  }
  .versions {
    font-size: 11px;
    gap: 2px 12px;
    padding-block: 8px;
  }
  .shortcuts {
    grid-template-columns: minmax(0, 1fr);
  }
}
/* Leave all five actions visible when English labels outgrow a single row. */
@container (max-width: 430px) {
  .menu-tabs:lang(en) {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
  }
  .menu-tabs:lang(en) :deep(button) {
    grid-column: span 2;
    min-height: 36px;
    white-space: normal;
  }
  .menu-tabs:lang(en) :deep(button:nth-child(-n + 2)) {
    grid-column: span 3;
  }
}
</style>
