<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { Image, Grid2x2, RefreshCw, History } from '@lucide/vue'
import { online, reconnect, connecting, snapshot } from '../client'
import { activeCount } from './state'
import MenuTabs from '../ui/MenuTabs.vue'
import SamplingRuns from './SamplingRuns.vue'
import SamplingTask from './SamplingTask.vue'
import { selectRun, type SamplingSession, type SamplingRun } from './samplingSession'

const props = defineProps<{ session: SamplingSession }>()
defineEmits<{ back: []; models: [] }>()
const picker = ref(false)
const local = computed(() => snapshot.value.capabilities.features.includes('local_sampling'))
const reload = ref(0)
function shortcut(run?: SamplingRun) {
  if (locked.value && (local.value || props.session.run)) return
  picker.value = false
  if (run && props.session.run?.id === run.id) reload.value++
  selectRun(props.session, run)
}
const tabs = [
  {
    id: 'single',
    get label() {
      return tx('单图采样')
    },
    icon: Image,
  },
  {
    id: 'compare',
    get label() {
      return tx('权重对比')
    },
    icon: Grid2x2,
  },
] as const
const locked = ref(false),
  running = ref(false)
function setLock(disabled: boolean, busy: boolean) {
  if (disabled) picker.value = false
  locked.value = disabled
  running.value = busy
}
const supported = computed(
  () => online.value && snapshot.value.capabilities.features.includes('weight_trials'),
)
</script>
<template>
  <section class="workspace-page sampling-page" :aria-label="tx('生图采样')">
    <div class="sampling-toolbar">
      <MenuTabs
        id="sampling"
        v-model="session.mode"
        :items="tabs"
        :disabled="locked && supported"
        :label="tx('采样方式')"
      />
      <span v-if="supported" class="device" :class="{ waiting: activeCount }">
        {{
          running
            ? tx('正在生成，训练设备使用中')
            : activeCount
              ? tx('训练队列有任务，空闲后可生成')
              : tx('确认生成后才使用训练设备')
        }}
      </span>
      <div id="local-records"></div>
      <button
        v-if="supported && local && !session.run"
        class="outline training-shortcut"
        :disabled="locked"
        :aria-expanded="picker"
        @click="picker = !picker"
      >
        <History :size="15" />
        {{ tx('训练记录') }}
      </button>
    </div>
    <div id="sampling-panel" role="tabpanel" :aria-labelledby="'sampling-' + session.mode">
      <div v-if="!supported" class="offline-sampling">
        <Image :size="30" />
        <strong>{{ online ? tx('当前引擎不支持生图采样') : tx('未连接本机引擎') }}</strong>
        <p>
          {{
            online
              ? tx('请使用支持权重对比的 LP-Trainer。')
              : tx('连接后可从模型管理选择底模，也可以复用训练记录。')
          }}
        </p>
        <button v-if="!online" class="outline" :disabled="connecting" @click="reconnect()">
          <RefreshCw :size="15" />
          {{ tx('重新连接') }}
        </button>
      </div>
      <template v-else>
        <SamplingRuns
          v-if="picker || (!local && !session.run)"
          :session="session"
          :inline="local"
          @select="shortcut"
          @close="picker = false"
        />
        <SamplingTask
          v-if="session.run || local"
          :key="(session.run?.id ?? 'local') + ':' + reload"
          :run="session.run"
          :session="session"
          :local-enabled="local"
          @lock="setLock"
          @change-run="local ? (picker = !picker) : shortcut()"
          @local="shortcut()"
          @models="$emit('models')"
          @back="$emit('back')"
        />
      </template>
    </div>
  </section>
</template>
<style scoped>
.sampling-toolbar {
  flex: none;
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 0 var(--gutter-page);
  box-shadow: inset 0 -1px var(--line);
}
.menu-tabs :deep(button) {
  font-size: 14px;
  min-height: 48px;
  padding-inline: 16px;
}
.device {
  margin-left: auto;
  color: var(--muted);
  font-size: 12px;
}
.waiting {
  color: var(--warn);
}
#sampling-panel {
  display: flex;
  flex-direction: column;
  min-height: 0;
  flex: 1;
}
#local-records:empty {
  display: none;
}
#local-records :deep(.history) {
  width: auto;
  max-width: 100%;
  min-height: 30px;
  height: 30px;
  margin: 0;
  font-size: 13px;
}
@container (max-width:785px) {
  .sampling-toolbar > .device {
    display: none;
  }
  #local-records {
    margin-left: auto;
  }
}
@container (max-width:570px) {
  .sampling-toolbar {
    flex-wrap: wrap;
  }
  #local-records:not(:empty) {
    order: 4;
    flex: 1 0 100%;
    display: flex;
    justify-content: flex-end;
    padding-bottom: 6px;
  }
  .menu-tabs {
    min-width: 143px;
  }
}
.training-shortcut {
  font-size: 13px;
  min-height: 30px;
  padding: 4px 10px;
  flex: none;
}
.training-shortcut[aria-expanded='true'] {
  color: var(--selection-fg);
  background: var(--selection-bg);
}
.offline-sampling {
  margin: auto;
  text-align: center;
  padding: 24px;
}
.offline-sampling > svg {
  margin: 0 auto 12px;
  display: block;
  color: var(--a);
}
@container (max-width: 570px) {
  .device {
    display: none;
  }
  .sampling-toolbar {
    gap: 4px;
    padding-inline: 6px;
  }
  .training-shortcut {
    padding: 4px;
    font-size: 12px;
  }
  .training-shortcut svg {
    display: none;
  }
  .menu-tabs {
    flex: 1;
  }
  .menu-tabs :deep(button) {
    padding-inline: 5px;
    flex: 1;
    min-height: 38px;
    font-size: 13px;
  }
}
</style>
