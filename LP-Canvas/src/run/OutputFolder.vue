<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { FolderOpen, FolderSearch } from '@lucide/vue'
import { api, notify, online, snapshot } from '../client'
import { errorMessage } from '../format'
import type { Artifact, Run } from './protocol'
import { data, loading } from './assets'
import { folderProblem } from './resultInfo'
import { target } from './state'

const props = defineProps<{ run: Run; item?: Artifact; compact?: boolean; checkpoint?: boolean }>()
const busy = ref(false)
const unavailable = computed(() => target.value?.id === props.run.id && !!folderProblem(data.value))
const label = computed(() =>
  !props.item
    ? tx('打开输出目录')
    : tx(
        '定位第 {0} 步{1}{2}',
        props.item.step,
        props.item.ema ? ' EMA' : '',
        props.checkpoint ? tx(' 续训检查点') : tx(' 权重文件'),
      ),
)
async function open() {
  if (busy.value || !props.run.directory || (props.item && !props.item.id)) return
  busy.value = true
  try {
    await api('/runs/' + props.run.id + '/open-folder', props.item ? { artifact: props.item.id } : {})
  } catch (err) {
    notify(errorMessage(err))
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <button
    v-if="snapshot.capabilities.output_folder && run.directory && !unavailable && (!item || item.id)"
    class="output-folder"
    :disabled="!online || busy || (loading && target?.id === run.id)"
    :aria-label="label"
    :title="label"
    @click="open"
  >
    <component :is="item ? FolderSearch : FolderOpen" :size="15" />
    <span v-if="!compact">{{ item ? tx('定位文件') : tx('打开目录') }}</span>
  </button>
</template>
<style scoped>
.output-folder {
  color: var(--a);
  font-size: 12px;
  flex: none;
  padding: 4px;
  gap: 5px;
}
</style>
