<script setup lang="ts">
import KeyHint from './KeyHint.vue'
import { defineAsyncComponent, ref } from 'vue'
import { Database, HardDrive, Keyboard, Palette } from '@lucide/vue'
import { online, snapshot } from '../client'
import AppearanceSettings from './AppearanceSettings.vue'
import ServiceSettings from './ServiceSettings.vue'
import MenuTabs from './MenuTabs.vue'
import Modal from './Modal.vue'

const version = __CANVAS_VERSION__
const StorageSettings = defineAsyncComponent(() => import('./StorageSettings.vue'))
const pages = [
  { id: 'appearance', label: '外观', icon: Palette },
  { id: 'service', label: '资源与服务', icon: HardDrive },
  { id: 'storage', label: '存储空间', icon: Database },
  { id: 'shortcuts', label: '快捷键', icon: Keyboard },
] as const
const props = defineProps<{ initial: 'appearance' | 'service' }>()
const emit = defineEmits<{ close: [] }>()
const page = ref<(typeof pages)[number]['id']>(props.initial)
const confirming = ref(false)
const shortcuts = [
  ['打开本地工作流', 'Ctrl + O'],
  ['保存工作流', 'Ctrl + S'],
  ['另存为工作流', 'Ctrl + Shift + S'],
  ['重命名选中的页签', 'F2'],
  ['打开工作流页签菜单', 'Shift + F10'],
  ['打开设置', 'Ctrl + ,'],
  ['适应视图', 'F'],
  ['添加节点', '空格'],
  ['撤销', 'Ctrl + Z'],
  ['重做', 'Ctrl + Y'],
  ['复制', 'Ctrl + C'],
  ['粘贴', 'Ctrl + V'],
  ['创建副本', 'Ctrl + D'],
  ['全选节点', 'Ctrl + A'],
  ['组成分组', 'Ctrl + G'],
  ['取消分组', 'Ctrl + Shift + G'],
  ['删除所选节点或连线', 'Delete'],
  ['取消当前操作', 'Esc'],
]
</script>
<template>
  <Modal class="settings-dialog" :title="confirming ? '退出本机训练服务' : '设置'" @close="emit('close')">
    <MenuTabs v-if="!confirming" id="settings" v-model="page" label="设置页面" :items="pages" />
    <div
      :key="page"
      class="settings-panel"
      :class="{ 'storage-page': page === 'storage' }"
      :tabindex="page === 'shortcuts' ? 0 : undefined"
      id="settings-panel"
      :role="confirming ? undefined : 'tabpanel'"
      :aria-labelledby="confirming ? undefined : 'settings-' + page"
    >
      <AppearanceSettings v-if="page === 'appearance'" />
      <StorageSettings v-else-if="page === 'storage'" />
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
        <p>在画布上使用这些快捷键。编辑输入框时保留文本快捷键。</p>
      </template>
    </div>
    <template v-if="!confirming" #footer>
      <div class="versions">
        <span>LP-Canvas {{ version }}</span>
        <span v-if="online">LP-Trainer {{ snapshot.capabilities.engine_version }}</span>
      </div>
      <button class="outline" @click="emit('close')">关闭</button>
    </template>
  </Modal>
</template>
<style scoped>
.settings-dialog {
  width: min(92vw, 680px);
}
.settings-dialog :deep(.modal-content) {
  padding: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.menu-tabs {
  flex: none;
  margin-inline: 21px;
}
.settings-panel {
  padding: 16px 21px;
  overflow: auto;
  overscroll-behavior: contain;
  outline-offset: -3px;
}
.settings-panel[role='tabpanel'] {
  height: 352px;
}
.settings-panel.storage-page {
  height: auto;
  min-height: min(352px, 46dvh);
  max-height: 62dvh;
}
@media (max-width: 520px) {
  .menu-tabs :deep(button svg) {
    display: none;
  }
  .menu-tabs :deep(button) {
    padding-inline: 3px;
    font-size: 12px;
    flex: 1;
  }
}
.versions {
  display: flex;
  flex-wrap: wrap;
  gap: 3px 18px;
  margin-right: auto;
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
  padding: 9px 0;
  font-size: 13px;
}
.shortcuts dd {
  margin: 0;
  color: var(--a);
}
@media (max-width: 560px) {
  .menu-tabs {
    margin-inline: 12px;
  }
  .settings-panel {
    padding: 14px 12px;
  }
  .versions {
    flex-direction: column;
    font-size: 11px;
  }
  .shortcuts {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
